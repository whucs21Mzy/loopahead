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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raven_chat_quality import answer_quality, greedy_token_id
from sglang_recurrent.modeling.ouro_chat import decode_ouro_output


def default_rope(config, device=None, seq_len=None):
    dim = config.head_dim
    return 1.0 / config.rope_theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32)/dim), 1.0


def hf_cache_mask_sizes(cache, query_length, layer_idx=0):
    """HF4 passed cache_position; HF5 passes an integer query length.

    Preserve the released full causal mask and per-loop KV lengths. Only the
    argument convention is adapted; no serving math or checkpoint edits.
    """
    length = query_length if isinstance(query_length, int) else query_length.shape[0]
    return cache.get_seq_length(layer_idx) + length, 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("models/Ouro-1.4B"))
    parser.add_argument("--manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-ids", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--cap", type=int, default=192)
    parser.add_argument("--use-cache", action="store_true", help="Use independent HF loop-indexed KV for longer reference outputs")
    parser.add_argument("--compare-serving", type=Path, help="Saved serving requests; compare exactly the retained HF output prefix")
    parser.add_argument("--verify-cache-prefix", type=int, default=16,
        help="Compare cached and uncached HF logits on identical prefixes; diagnostic time only")
    args = parser.parse_args()
    if args.cap < 1 or args.verify_cache_prefix < 0:
        parser.error("cap must be positive and verification count nonnegative")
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
    module = sys.modules[cls.__module__]
    module.OuroRotaryEmbedding.compute_default_rope_parameters = staticmethod(default_rope)
    if args.use_cache:
        module.UniversalTransformerCache.get_mask_sizes = hf_cache_mask_sizes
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
                generated, margins, cache = [], [], None
                started = time.perf_counter()
                for step in range(args.cap):
                    result = model(current, use_cache=args.use_cache, past_key_values=cache,
                        exit_at_step=config.total_ut_steps-1, logits_to_keep=1)
                    logits = result.logits[0, -1]
                    token = greedy_token_id(logits)
                    values, ids = logits.topk(2)
                    cache_check = {}
                    if args.use_cache and step < args.verify_cache_prefix:
                        same_input = torch.tensor([case['input_ids'] + generated], device='cuda')
                        uncached = model(same_input, use_cache=False,
                            exit_at_step=config.total_ut_steps - 1, logits_to_keep=1).logits[0, -1]
                        cache_check = dict(cache_uncached_top1_equal=greedy_token_id(uncached) == token,
                            cache_uncached_max_abs=float((uncached.float() - logits.float()).abs().max()))
                    generated.append(token)
                    margins.append({"step": step, "top2_ids": ids.tolist(),
                                    "top2_logits": values.float().tolist(), "margin": float(values[0]-values[1]), **cache_check})
                    if token in case["eos_token_ids"]:
                        break
                    next_input = torch.tensor([[token]], device="cuda")
                    if args.use_cache:
                        cache = result.past_key_values
                        if cache is None:
                            raise RuntimeError('HF reference did not return loop-indexed KV')
                        current = next_input
                    else:
                        current = torch.cat((current, next_input), dim=1)
                text = tokenizer.decode(generated, skip_special_tokens=True)
                decoded = decode_ouro_output(tokenizer, generated, entered_thinking=case.get('enable_thinking', False))
                parts = decoded['thinking']
                row = {"manifest": str(manifest.resolve()), "template_variant": case["template_variant"],
                       "prompt_id": case["prompt_id"], "name": case["name"], "text": text,
                       "prompt_token_ids": case["input_ids"], "output_ids": generated, "top2": margins,
                       "finish_reason": "eos_or_chat_turn" if generated[-1] in case["eos_token_ids"] else "length",
                       "thinking": parts, "raw_text": decoded['raw_text'],
                       "quality": (answer_quality(parts['answer'] or '', case["expected"])
                           if case['expected'] is not None else {'answer_status': 'not_scored'}),
                       "seconds": time.perf_counter()-started}
                records.append(row)
                (args.output/"requests.json").write_text(json.dumps(records, ensure_ascii=False, indent=2))
                print(json.dumps({k:v for k,v in row.items() if k not in ("prompt_token_ids", "output_ids", "top2", "thinking", "raw_text")}, ensure_ascii=False), flush=True)
    (args.output/"audit.json").write_text(json.dumps({"model": path, "model_class": cls.__module__+"."+cls.__name__,
        "steps": config.total_ut_steps, "dtype": "bfloat16", "attention": "eager", "use_cache": args.use_cache,
        "greedy": "argmax", "serving_math_imported": False, "HF_timings_are_diagnostic": True,
        "hf5_cache_signature_adapted": args.use_cache,
        "cache_prefix_checks": sum('cache_uncached_top1_equal' in item for r in records for item in r['top2']),
        "cache_prefix_top1_mismatches": sum(item.get('cache_uncached_top1_equal') is False for r in records for item in r['top2']),
        "source_sha256": hashlib.sha256((args.model/"modeling_ouro.py").read_bytes()).hexdigest()}, indent=2))
    (args.output/'outputs.txt').write_text('\n\n'.join(
        f'===== {r["name"]} | {r["finish_reason"]} =====\n{r["raw_text"]}' for r in records))
    if args.compare_serving:
        serving = json.loads(args.compare_serving.read_text())
        comparisons = []
        for row in records:
            matches = [r for r in serving if r['prompt_id'] == row['prompt_id'] and r.get('round', 0) == 0]
            if len(matches) != 1:
                raise ValueError('HF comparison needs one serving round-zero request per prompt')
            other = matches[0]
            length = min(len(row['output_ids']), len(other['output_ids']))
            difference = next((i for i in range(length) if row['output_ids'][i] != other['output_ids'][i]), None)
            # A serving output shorter than a length-capped HF output cannot be
            # labelled exact merely because the overlapping prefix matches.
            comparable = (length == len(row['output_ids']) if row['finish_reason'] == 'length'
                          else row['output_ids'] == other['output_ids'])
            comparisons.append(dict(prompt_id=row['prompt_id'], name=row['name'],
                input_ids_exact=row['prompt_token_ids'] == other['prompt_token_ids'],
                compared_tokens=length, first_difference=difference,
                hf_prefix_exact=comparable and difference is None,
                scope='HF prefix only' if row['finish_reason'] == 'length' else 'HF full EOS output'))
        (args.output/'serving_comparison.json').write_text(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
