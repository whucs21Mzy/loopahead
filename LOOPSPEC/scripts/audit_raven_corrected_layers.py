"""Actual checkpoint native-block/HF parity with identical SDPA and initial states.

Isolates model mathematics from scheduler, Triton attention, and CUDA graphs.
Native RadixAttention is replaced only inside this diagnostic with the same
PyTorch SDPA as the reference, maintaining one KV timeline per logical layer.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers.dynamic_module_utils import get_class_from_dynamic_module

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sglang_recurrent.integrations.huggingface import RavenConfig, register_recurrent_configs, load_recurrent_tokenizer
from sglang_recurrent.modeling.contracts import RecurrentState
from sglang_recurrent.modeling.serving import RecurrentServingModel
from sglang.srt.distributed import init_distributed_environment, initialize_model_parallel
from sglang.srt.runtime_context import get_parallel
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.srt.layers.radix_attention import RadixAttention


def error(a, b):
    diff = (a.float() - b.float()).abs()
    return {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
            "exact": bool(torch.equal(a, b))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument('--model', type=Path, default=Path('models/huginn-0125'))
    parser.add_argument('--dtype', choices=('float32', 'bfloat16'), default='bfloat16')
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--tokens', type=int, default=3)
    parser.add_argument('--prompt', default='Q: What is 17 times 23?\nA: 17 times 23 is')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.model.resolve()
    dtype = getattr(torch, args.dtype)
    config = RavenConfig(**json.loads((path / "config.json").read_text()))
    config._name_or_path = str(path)
    config.strict_recurrent_weights = True
    register_recurrent_configs()
    server = ServerArgs(model_path=str(path), dtype=args.dtype)
    set_global_server_args_for_scheduler(server)
    init_distributed_environment(world_size=1, rank=0, local_rank=0,
                                distributed_init_method="tcp://127.0.0.1:48706")
    initialize_model_parallel()
    cls = get_class_from_dynamic_module("raven_modeling_minimal.RavenForCausalLM", str(path), local_files_only=True)
    cls._tied_weights_keys = {"lm_head.weight": "transformer.wte.weight"}
    if not config.tie_embeddings:
        from raven_reference_loader import load_released_raven
        reference, remote = load_released_raven(path, config, dtype=dtype)
    else:
        reference = cls.from_pretrained(str(path), config=config, dtype=dtype,
                                       local_files_only=True).eval().to("cuda")
        remote = sys.modules[cls.__module__]
    parallel = get_parallel().override(attn_tp_size=1, attn_tp_rank=0,
                                      attn_dp_size=1, attn_dp_rank=0)
    with parallel, torch.no_grad():
        torch.set_default_dtype(dtype)
        native = RecurrentServingModel(config).to("cuda").eval()
        torch.set_default_dtype(torch.float32)
        native.load_weights(reference.state_dict().items())
        # This is a math-isolation diagnostic, not a serving kernel benchmark.
        # Use native PyTorch fallbacks instead of optional host-toolchain JIT.
        for module in native.modules():
            if hasattr(module, 'cast_x_before_out_mul') and hasattr(module, 'forward_native'):
                module._forward_method = module.forward_native
            if hasattr(module, 'is_neox_style') and hasattr(module, 'forward_native'):
                module._forward_method = module.forward_native
        print("All trained weights loaded under strict coverage", flush=True)
        native_trace, ref_trace, native_kv = [], [], {}
        role_id = [0]
        def attend(layer, q, k, v, batch, **kwargs):
            key = role_id[0]
            q = q.view(1, -1, layer.tp_q_head_num, layer.head_dim).transpose(1, 2)
            k = k.view(1, -1, layer.tp_k_head_num, layer.head_dim).transpose(1, 2)
            v = v.view(1, -1, layer.tp_v_head_num, layer.head_dim).transpose(1, 2)
            if key in native_kv:
                k = torch.cat((native_kv[key][0], k), 2)
                v = torch.cat((native_kv[key][1], v), 2)
            # HuginnDynamicCache materializes its position dictionaries as
            # contiguous B/H/S/D stacks before SDPA.
            k, v = k.contiguous(), v.contiguous()
            native_kv[key] = (k.clone(), v.clone())
            if q.shape[2] == k.shape[2]:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            else:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)
            role_id[0] += 1
            return out.transpose(1, 2).reshape(-1, layer.tp_q_head_num * layer.head_dim)
        handles = []
        for executor in (native.pre_executor, native.recurrent_executor, native.post_executor):
            for block in executor.blocks:
                handles.append(block.register_forward_hook(lambda m, inp, out: native_trace.append(out.clone())))
        for blocks in (reference.transformer.prelude, reference.transformer.core_block, reference.transformer.coda):
            for block in blocks:
                handles.append(block.register_forward_hook(lambda m, inp, out: ref_trace.append(out.reshape(-1, config.hidden_size).clone())))
        cache = remote.HuginnDynamicCache(lookup_strategy="full")
        tokenizer = load_recurrent_tokenizer(path, local_files_only=True)
        ids = torch.tensor(tokenizer.encode(args.prompt, add_special_tokens=True), device='cuda')
        offset = 0
        records = []
        with patch.object(RadixAttention, "forward", attend):
            for step in range(args.tokens):
                native_trace.clear()
                ref_trace.clear()
                role_id[0] = 0
                pos = torch.arange(offset, offset + ids.numel(), device="cuda")
                state = native.pre_executor(ids, pos, SimpleNamespace())
                initial = state.hidden.clone()
                result = reference(ids[None, :], input_states=initial[None, :], num_steps=args.steps,
                                   past_key_values=cache, use_cache=True, cache_position=pos)
                for _ in range(args.steps):
                    state = native.recurrent_executor(state, SimpleNamespace())
                hidden = state.hidden
                if native.post_executor.normalize_before_blocks:
                    hidden = native.post_executor.final_norm(hidden)
                for block in native.post_executor.blocks:
                    hidden = block(pos, hidden, SimpleNamespace())
                hidden = native.post_executor.final_norm(hidden)
                logits = F.linear(hidden, native.post_executor.lm_head.weight).float()
                layers = [dict(layer=i, **error(a, b)) for i, (a, b) in enumerate(zip(native_trace, ref_trace, strict=True))]
                kv = []
                core_end = config.n_layers_in_prelude + config.n_layers_in_recurrent_block * args.steps
                for key, (nk, nv) in native_kv.items():
                    refkey = key if key < core_end else -(key - core_end + 1)
                    rk = torch.stack(list(cache.key_cache[refkey].values()), dim=-2)
                    rv = torch.stack(list(cache.value_cache[refkey].values()), dim=-2)
                    kv.append({"logical_layer": key, "key": error(nk, rk), "value": error(nv, rv)})
                record = {"step": step, "input_ids": ids.tolist(), "positions": pos.tolist(),
                          "layers": layers, "kv": kv, "logits": error(logits, result.logits[0]),
                          "native_top1": int(logits[-1].argmax()), "reference_top1": int(result.logits[0, -1].argmax())}
                records.append(record)
                (args.output / "layers.json").write_text(json.dumps(records, indent=2))
                print(json.dumps({"step": step, "max_hidden_error": max(x["max_abs"] for x in layers),
                                  "first_nonexact_layer": next((x["layer"] for x in layers if not x["exact"]), None),
                                  "logits": record["logits"], "top1": [record["native_top1"], record["reference_top1"]]}), flush=True)
                offset += ids.numel()
                ids = torch.tensor([record["reference_top1"]], device="cuda")
        (args.output / 'model_audit.json').write_text(json.dumps(dict(
            model=str(path), layout=native.spec.block_layout, dtype=args.dtype,
            hidden_size=config.hidden_size, q_heads=config.num_attention_heads,
            kv_heads=config.num_key_value_heads, steps=args.steps,
            logical_layers=core_end + config.n_layers_in_coda,
            strict_weight_coverage=True, diagnostic_only=True,
            attention='identical PyTorch SDPA; native serving attention NOT tested here'), indent=2))
        for handle in handles:
            handle.remove()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
