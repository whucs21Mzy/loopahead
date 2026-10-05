"""Independent released HF forward/cache, official chat inputs, normal EOS.

No serving blocks or attention replacements. Retrofitted checkpoints require the
local HF5 config compatibility shim; the downloaded model forward is untouched.
Two initial-state policies are explicitly separated: released GPU RNG and an
opt-in position bank for RNG isolation. SDPA/cuBLAS remain the released path.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from raven_chat_quality import answer_quality, greedy_token_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("models/huginn-0125"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--steps", type=int, default=32,
                        help="independent HF quality diagnostic; never mix different S in speed comparisons")
    parser.add_argument("--prompt-ids", type=int, nargs="+")
    parser.add_argument("--policies", nargs="+", choices=("released", "position"), default=["released", "position"])
    args = parser.parse_args()
    if args.steps < 1 or args.max_new_tokens < 1:
        parser.error("positive steps and output limit required")
    cases = json.loads(args.manifest.read_text())
    if args.prompt_ids is not None:
        if not set(args.prompt_ids) <= {r["prompt_id"] for r in cases}:
            parser.error("prompt ID missing in manifest")
        cases = [r for r in cases if r["prompt_id"] in args.prompt_ids]
    args.output.mkdir(parents=True, exist_ok=False)
    path = str(args.model.resolve())
    config_cls = get_class_from_dynamic_module("raven_config_minimal.RavenConfig", path, local_files_only=True)
    cls = get_class_from_dynamic_module("raven_modeling_minimal.RavenForCausalLM", path, local_files_only=True)
    # Transformers 5 tied-weight metadata compatibility only; forward untouched.
    if isinstance(cls._tied_weights_keys, list):
        cls._tied_weights_keys = {"lm_head.weight": "transformer.wte.weight"}
    raw = json.loads((args.model / 'config.json').read_text())
    compatibility = ['Transformers5 tied-weight metadata']
    if not raw.get('tie_embeddings', True):
        from sglang_recurrent.integrations.huggingface import RavenConfig
        config_cls = RavenConfig
        compatibility.append('HF5 config initialization ordering only; model forward unchanged')
    config = config_cls(**raw)
    if not config.tie_embeddings:
        from raven_reference_loader import load_released_raven
        model, _ = load_released_raven(path, config, dtype=torch.bfloat16)
        compatibility.append('Strict original-class construction/loading; HF4 model omits HF5 post_init metadata')
    else:
        model = cls.from_pretrained(path, config=config, dtype=torch.bfloat16, local_files_only=True).eval().to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(path, config=config, local_files_only=True, trust_remote_code=False)
    cache_cls = sys.modules[cls.__module__].HuginnDynamicCache
    bank = None
    if "position" in args.policies:
        bank = torch.empty((config.max_position_embeddings, config.n_embd), dtype=torch.bfloat16, device="cpu")
        torch.nn.init.trunc_normal_(bank, mean=0, std=config.init_values["std"],
            a=-3*config.init_values["std"], b=3*config.init_values["std"],
            generator=torch.Generator(device="cpu").manual_seed(0))
        bank.mul_(model.emb_scale)
        bank = bank.to("cuda")
    records = []
    with torch.inference_mode():
        for policy in args.policies:
            for case in cases:
                torch.manual_seed(0)
                current = torch.tensor([case["input_ids"]], device="cuda")
                cache = cache_cls(lookup_strategy="full")
                offset, ids, steps = 0, [], []
                started = time.perf_counter()
                for step in range(args.max_new_tokens):
                    positions = torch.arange(offset, offset + current.shape[1], device="cuda")
                    kwargs = {"input_states": bank.index_select(0, positions)[None]} if policy == "position" else {}
                    result = model(current, num_steps=args.steps, past_key_values=cache,
                                   use_cache=True, cache_position=positions, **kwargs)
                    logits = result.logits[0, -1]
                    values, tokens = logits.topk(2)
                    # Match HF greedy generation's argmax tie rule; topk is
                    # diagnostic only and must not determine the output ID.
                    token = greedy_token_id(logits)
                    ids.append(token)
                    steps.append({"step": step, "top2_ids": tokens.tolist(),
                                  "top2_logits": values.float().tolist(), "margin": float(values[0]-values[1])})
                    if token in case["eos_token_ids"]:
                        break
                    offset += current.shape[1]
                    current = torch.tensor([[token]], device="cuda")
                text = tokenizer.decode(ids, skip_special_tokens=True)
                row = {"policy": policy, "prompt_id": case["prompt_id"], "name": case["name"],
                       "prompt_token_ids": case["input_ids"], "output_ids": ids,
                       "text": text, "text_with_special_tokens": tokenizer.decode(ids, skip_special_tokens=False),
                       "eos_terminated": ids[-1] in case["eos_token_ids"],
                       "finish_reason": "eos" if ids[-1] in case["eos_token_ids"] else "length",
                       "seconds": time.perf_counter()-started,
                       "quality": (answer_quality(text, case["expected"]) if case['expected'] is not None
                                   else {'answer_status': 'not_scored', 'manual_review_required': True}), "top2": steps}
                records.append(row)
                (args.output / "requests.json").write_text(json.dumps(records, ensure_ascii=False, indent=2))
                print(json.dumps({k: row[k] for k in ("policy", "name", "text", "finish_reason", "quality", "seconds")}, ensure_ascii=False), flush=True)
    (args.output / "model_audit.json").write_text(json.dumps({
        "model_class": cls.__module__+"."+cls.__name__, "config_class": config_cls.__module__+"."+config_cls.__name__,
        "S": args.steps, "dtype": "bfloat16", "initial_policies": args.policies,
        "greedy_selection": "torch.argmax; smallest ID on exact ties",
        "compatibility_changes": compatibility,
        "modeling_source_sha256": hashlib.sha256((args.model/"raven_modeling_minimal.py").read_bytes()).hexdigest(),
        "config_source_sha256": hashlib.sha256((args.model/"raven_config_minimal.py").read_bytes()).hexdigest(),
        "modeling_source":str((args.model/"raven_modeling_minimal.py").resolve()),
        "rotary_table_dtype":str(model.freqs_cis.dtype if hasattr(model, 'freqs_cis') else model.rotary_emb.inv_freq.dtype),
        "serving_math_imported": False, "HF_timings_are_diagnostic_not_matched_performance": True}, indent=2))


if __name__ == "__main__":
    main()
