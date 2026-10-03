"""Compare the downloaded Huginn implementation to saved serving outputs.

Transformers 5 compatibility is limited to config construction and tied-weight
metadata. The checkpoint's forward, blocks, attention, RoPE and cache code run
unchanged. No serving implementation is changed by this diagnostic.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch
from transformers import AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sglang_recurrent.integrations.huggingface import RavenConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("models/huginn-0125"))
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cls = get_class_from_dynamic_module("raven_modeling_minimal.RavenForCausalLM",
                                      str(args.model), local_files_only=True)
    cls._tied_weights_keys = {"lm_head.weight": "transformer.wte.weight"}
    config = RavenConfig(**json.loads((args.model / "config.json").read_text()))
    print("Loading released model forward with Transformers 5 config/tie metadata compatibility", flush=True)
    model = cls.from_pretrained(str(args.model), config=config, dtype=torch.bfloat16,
                                local_files_only=True).eval().to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    cache_cls = sys.modules[cls.__module__].HuginnDynamicCache
    root = Path("results/raven_matched_2k_20261001/raven")
    source_specs = [("arithmetic", root / "gpu6/arithmetic/sglang/native_sglang/requests.json")]
    source_specs += [("mixed", root / "gpu8/mixed/loopspec/native/requests.json")]
    requests = []
    for suite, source in source_specs:
        for row in json.loads(source.read_text()):
            if row["round"] == 0:
                requests.append((suite, source, row))
    results = []
    for suite, source, row in requests:
        torch.manual_seed(0)
        prompt = row["prompt_token_ids"]
        current = torch.tensor([prompt], dtype=torch.long, device="cuda")
        cache = cache_cls(lookup_strategy="full")
        output_ids, topk = [], []
        offset = 0
        started = time.perf_counter()
        with torch.inference_mode():
            for step in range(args.tokens):
                positions = torch.arange(offset, offset + current.shape[1], device="cuda")
                result = model(current, num_steps=32, past_key_values=cache,
                               use_cache=True, cache_position=positions)
                logits = result.logits[0, -1]
                token = int(logits.argmax())
                output_ids.append(token)
                if step < 5:
                    values, ids = logits.topk(5)
                    topk.append({"step": step, "ids": ids.tolist(), "logits": values.tolist(),
                                 "pieces": [tokenizer.decode([x]) for x in ids.tolist()]})
                offset += current.shape[1]
                current = torch.tensor([[token]], dtype=torch.long, device="cuda")
        old = row["output_ids"][:len(output_ids)]
        mismatch = next((i for i, (a, b) in enumerate(zip(old, output_ids)) if a != b), None)
        record = {"suite": suite, "prompt_id": row["prompt_id"], "source": str(source),
                  "prompt_token_ids": prompt, "prompt": tokenizer.decode(prompt),
                  "output_ids": output_ids, "text": tokenizer.decode(output_ids, skip_special_tokens=False),
                  "saved_serving_text_prefix": row["text"][:500],
                  "saved_serving_ids_prefix": old, "first_id_mismatch": mismatch,
                  "eos_positions": [i for i, x in enumerate(output_ids) if x in (65505, 65508)],
                  "seconds": time.perf_counter() - started, "topk": topk}
        results.append(record)
        (args.output / "requests.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
        print(json.dumps({k: record[k] for k in ("suite", "prompt_id", "text", "first_id_mismatch", "seconds")}), flush=True)
    biases = [{"name": name, "max_abs": float(parameter.abs().max())}
              for name, parameter in model.named_parameters() if name.endswith("qk_bias")]
    (args.output / "model_audit.json").write_text(json.dumps({
        "model_class": cls.__module__ + "." + cls.__name__, "dtype": str(next(model.parameters()).dtype),
        "steps": 32, "tokens": args.tokens, "qk_bias": biases,
        "compatibility_changes": ["RavenConfig constructor", "Transformers5 tied-weight metadata"],
    }, indent=2))


if __name__ == "__main__":
    main()
