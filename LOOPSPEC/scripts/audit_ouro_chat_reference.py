"""Independent downloaded Ouro HF forward, official inputs and chat EOS.

No serving imports/math. Eager attention and no cache are explicit diagnostic
choices, not a matched speed baseline. Transformers 5 metadata/default-RoPE
compatibility leaves the downloaded model's forward equations unchanged.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from transformers import AutoTokenizer, PretrainedConfig
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

from raven_chat_quality import answer_quality, greedy_token_id


def default_rope(config, device=None, seq_len=None):
    dim = config.head_dim
    return 1.0 / config.rope_theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32)/dim), 1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("models/Ouro-1.4B"))
    parser.add_argument("--manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-ids", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--cap", type=int, default=192)
    args = parser.parse_args()
    if args.cap < 1:
        parser.error("cap must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    path = str(args.model.resolve())
    cfg = json.loads((args.model/"config.json").read_text())
    config = PretrainedConfig(**cfg)
    config.pad_token_id = cfg.get("pad_token_id")
    config.output_attentions = config.output_hidden_states = False
    config._attn_implementation = "eager"
    ROPE_INIT_FUNCTIONS.setdefault("default", default_rope)
    cls = get_class_from_dynamic_module("modeling_ouro.OuroForCausalLM", path, local_files_only=True)
    cls._tied_weights_keys = {}
    sys.modules[cls.__module__].OuroRotaryEmbedding.compute_default_rope_parameters = staticmethod(default_rope)
    model = cls.from_pretrained(path, config=config, dtype=torch.bfloat16, local_files_only=True).eval().to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=True)
    records = []
    with torch.inference_mode():
        for manifest in args.manifests:
            cases = json.loads(manifest.read_text())
            for case in cases:
                if case["prompt_id"] not in args.prompt_ids:
                    continue
                current = torch.tensor([case["input_ids"]], device="cuda")
                generated, margins = [], []
                started = time.perf_counter()
                for step in range(args.cap):
                    result = model(current, use_cache=False, exit_at_step=config.total_ut_steps-1, logits_to_keep=1)
                    logits = result.logits[0, -1]
                    token = greedy_token_id(logits)
                    values, ids = logits.topk(2)
                    generated.append(token)
                    margins.append({"step": step, "top2_ids": ids.tolist(),
                                    "top2_logits": values.float().tolist(), "margin": float(values[0]-values[1])})
                    if token in case["eos_token_ids"]:
                        break
                    current = torch.cat((current, torch.tensor([[token]], device="cuda")), dim=1)
                text = tokenizer.decode(generated, skip_special_tokens=True)
                row = {"manifest": str(manifest.resolve()), "template_variant": case["template_variant"],
                       "prompt_id": case["prompt_id"], "name": case["name"], "text": text,
                       "prompt_token_ids": case["input_ids"], "output_ids": generated, "top2": margins,
                       "finish_reason": "eos_or_chat_turn" if generated[-1] in case["eos_token_ids"] else "length",
                       "quality": answer_quality(text, case["expected"]), "seconds": time.perf_counter()-started}
                records.append(row)
                (args.output/"requests.json").write_text(json.dumps(records, ensure_ascii=False, indent=2))
                print(json.dumps({k:v for k,v in row.items() if k not in ("prompt_token_ids", "output_ids", "top2")}, ensure_ascii=False), flush=True)
    (args.output/"audit.json").write_text(json.dumps({"model": path, "model_class": cls.__module__+"."+cls.__name__,
        "steps": config.total_ut_steps, "dtype": "bfloat16", "attention": "eager", "use_cache": False,
        "greedy": "argmax", "serving_math_imported": False, "HF_timings_are_diagnostic": True,
        "source_sha256": hashlib.sha256((args.model/"modeling_ouro.py").read_bytes()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
