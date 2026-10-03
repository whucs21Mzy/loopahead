"""Check raw Ouro greedy repetition with its downloaded HF forward, no KV cache."""
import argparse
import json
from pathlib import Path
import time
import sys

import torch
from transformers import AutoTokenizer, PretrainedConfig
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS


def default_rope(config, device=None, seq_len=None):
    # Transformers 5 moved plain RoPE construction out of the public registry.
    dim = config.head_dim
    inv_freq = 1.0 / (config.rope_theta ** (
        torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    return inv_freq, 1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    path = Path("models/Ouro-1.4B")
    cfg = json.loads((path / "config.json").read_text())
    config = PretrainedConfig(**cfg)
    config.pad_token_id = cfg.get("pad_token_id")
    config.output_attentions = False
    config.output_hidden_states = False
    config._attn_implementation = "eager"
    ROPE_INIT_FUNCTIONS.setdefault("default", default_rope)
    cls = get_class_from_dynamic_module("modeling_ouro.OuroForCausalLM", str(path), local_files_only=True)
    cls._tied_weights_keys = {}
    # New HF initialization calls this method for plain RoPE; the downloaded
    # module predates that API. Its constructor uses the identical formula.
    sys.modules[cls.__module__].OuroRotaryEmbedding.compute_default_rope_parameters = staticmethod(default_rope)
    print("Loading downloaded Ouro HF forward; ordinary RoPE/config compatibility, eager attention, no cache", flush=True)
    model = cls.from_pretrained(str(path), config=config, dtype=torch.bfloat16,
                                local_files_only=True).eval().to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=True)
    root = Path("results/raven_ouro14_matched_3k_20261001/ouro14/gpu9")
    results = []
    with torch.inference_mode():
        for suite, mode in (("arithmetic", "fusion/online16commitlogits"),
                            ("mixed", "sglang/native_sglang")):
            old = json.loads((root / suite / mode / "requests.json").read_text())[0]
            ids = old["prompt_token_ids"]
            current = torch.tensor([ids], device="cuda", dtype=torch.long)
            generated = []
            started = time.perf_counter()
            for _ in range(64):
                out = model(current, use_cache=False, exit_at_step=3, logits_to_keep=1)
                token = int(out.logits[0, -1].argmax())
                generated.append(token)
                current = torch.cat((current, torch.tensor([[token]], device="cuda")), dim=1)
                if token == config.eos_token_id:
                    break
            result = {"suite": suite, "prompt_token_ids": ids, "steps": 4,
                      "attention": "eager", "use_cache": False, "output_ids": generated,
                      "text": tokenizer.decode(generated, skip_special_tokens=False),
                      "eos_hit": bool(generated and generated[-1] == config.eos_token_id),
                      "seconds": time.perf_counter() - started}
            results.append(result)
            (args.output / "requests.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
            print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
