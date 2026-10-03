"""Teacher-forced parity of released Huginn vs actual SGLang attention/KV writes."""
import argparse
from array import array
import json
import os
from pathlib import Path
import sys

import torch
from transformers.dynamic_module_utils import get_class_from_dynamic_module

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sglang_recurrent.integrations.sglang import install_sglang_config_compatibility, register_recurrent_models
from sglang_recurrent.integrations.huggingface import RavenConfig
from audit_raven_corrected_layers import error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--kv-splits", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["LOOPSPEC_RAVEN_POSITION_SEED"] = "0"
    path = Path("models/huginn-0125").resolve()
    config_parser = install_sglang_config_compatibility("LoopedRecurrentServingModel")
    register_recurrent_models()
    from sglang import bench_one_batch as bench
    from sglang.srt.server_args import ServerArgs, PortArgs, set_global_server_args_for_scheduler
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.model_executor import forward_batch_info
    from sglang.srt.mem_cache import memory_pool
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.srt.layers.radix_attention import RadixAttention

    forward_batch_info.clamp_position = forward_batch_info._clamp_position_native
    memory_pool.can_use_store_cache = lambda _bytes: False
    server = ServerArgs(model_path=str(path), model_config_parser=config_parser,
                        dtype="bfloat16", attention_backend="triton", page_size=1,
                        context_length=256, max_total_tokens=256, max_running_requests=1,
                        mem_fraction_static=.45)
    server.cuda_graph_config.decode.backend = Backend.DISABLED
    server.cuda_graph_config.prefill.backend = Backend.DISABLED
    if args.kv_splits is not None:
        server.triton_attention_num_kv_splits = args.kv_splits
    set_global_server_args_for_scheduler(server)
    loaded, tokenizer = bench.load_model(server, PortArgs.init_new(server), 0, 0)
    runner = loaded.torch_runner
    model = runner.model
    cls = get_class_from_dynamic_module("raven_modeling_minimal.RavenForCausalLM", str(path), local_files_only=True)
    cls._tied_weights_keys = {"lm_head.weight": "transformer.wte.weight"}
    config = RavenConfig(**json.loads((path / "config.json").read_text()))
    reference = cls.from_pretrained(str(path), config=config, dtype=torch.bfloat16,
                                   local_files_only=True).eval().to("cuda")
    remote = sys.modules[cls.__module__]
    handles, native_trace, ref_trace = [], [], []
    native_kv_inputs, native_kv_expected = [], {}
    def capture_kv_write(layer, inputs):
        _query, key, value, _batch = inputs[:4]
        native_kv_inputs.append((
            key.reshape(-1, layer.tp_k_head_num, layer.head_dim).transpose(0, 1)[None].clone(),
            value.reshape(-1, layer.tp_v_head_num, layer.v_head_dim).transpose(0, 1)[None].clone()))
    native_first, reference_first = {}, {}
    def save_input(target, name):
        def hook(_module, inputs):
            target[name] = inputs[0].reshape(input_ids.numel(), -1).clone()
        return hook
    def save_output(target, name, tuple_output=False):
        def hook(_module, _inputs, output):
            if tuple_output:
                output = output[0]
            target[name] = output.reshape(input_ids.numel(), -1).clone()
        return hook
    nb = model.pre_executor.blocks[0]
    rb = reference.transformer.prelude[0]
    for block, target, native in ((nb, native_first, True), (rb, reference_first, False)):
        handles.append(block.norm_1.register_forward_hook(save_output(target, "norm_1")))
        for name in ("norm_2", "norm_3", "norm_4"):
            handles.append(getattr(block, name).register_forward_hook(save_output(target, name)))
        attention = block.self_attn if native else block.attn
        projection = attention.qkv_proj if native else attention.Wqkv
        handles.append(projection.register_forward_hook(save_output(target, "qkv", native)))
        projection = attention.o_proj if native else attention.proj
        handles.append(projection.register_forward_pre_hook(save_input(target, "attention_output")))
        handles.append(projection.register_forward_hook(save_output(target, "o_proj", native)))
        projection = block.mlp.gate_up_proj if native else block.mlp.fc
        handles.append(projection.register_forward_hook(save_output(target, "mlp_fc", native)))
        projection = block.mlp.down_proj if native else block.mlp.proj
        handles.append(projection.register_forward_pre_hook(save_input(target, "mlp_gated")))
        handles.append(projection.register_forward_hook(save_output(target, "mlp_down", native)))
    def capture_native_qkv(_module, inputs):
        for name, value in zip(("query", "key", "value"), inputs[:3]):
            native_first[name] = value.reshape(input_ids.numel(), -1).clone()
    handles.append(nb.self_attn.attn.register_forward_pre_hook(capture_native_qkv))
    def capture_reference_qkv(_module, inputs, output):
        q, k, v = output.split(rb.attn.chunks, -1)
        q = q.reshape(1, input_ids.numel(), rb.attn.n_head, rb.attn.head_dim)
        k = k.reshape(1, input_ids.numel(), rb.attn.n_kv_heads, rb.attn.head_dim)
        if config.qk_bias:
            q_bias, k_bias = rb.attn.qk_bias.split(1, dim=0)
            q, k = (q + q_bias).to(q.dtype), (k + k_bias).to(q.dtype)
        q, k = remote.apply_rotary_emb_complex_like(q, k, reference.freqs_cis[:, positions])
        for name, value in (("query", q), ("key", k), ("value", v)):
            reference_first[name] = value.reshape(input_ids.numel(), -1).clone()
    handles.append(rb.attn.Wqkv.register_forward_hook(capture_reference_qkv))
    for executor in (model.pre_executor, model.recurrent_executor, model.post_executor):
        for block in executor.blocks:
            handles.append(block.register_forward_hook(lambda m, inp, out: native_trace.append(out.clone())))
            handles.append(block.self_attn.attn.register_forward_pre_hook(capture_kv_write))
    for blocks in (reference.transformer.prelude, reference.transformer.core_block, reference.transformer.coda):
        for block in blocks:
            handles.append(block.register_forward_hook(lambda m, inp, out: ref_trace.append(out.reshape(-1, config.hidden_size).clone())))
    records = []
    prompt = [65504, 14719, 58, 345, 55, 848, 402, 51, 328]
    sampling = SamplingParams(temperature=0, max_new_tokens=16)
    req = Req(rid="audit", origin_input_text="Solve: 17 * 23 =",
              origin_input_ids=array("q", prompt), sampling_params=sampling)
    req.full_untruncated_fill_ids = req.origin_input_ids
    req.fill_len = len(prompt)
    req.logprob_start_len = -1
    req.set_extend_input_len(req.fill_len)
    cache = remote.HuginnDynamicCache(lookup_strategy="full")
    input_ids = torch.tensor(prompt, device="cuda")
    offset = 0
    with torch.inference_mode():
        for step in range(args.steps):
            native_trace.clear()
            ref_trace.clear()
            native_kv_inputs.clear()
            native_first.clear()
            reference_first.clear()
            positions = torch.arange(offset, offset + input_ids.numel(), device="cuda")
            if step == 0:
                _, logits, batch = loaded.extend([req])
            else:
                _, logits = loaded.decode(input_ids, batch)
            initial = model.pre_executor.initial_hidden_by_position.index_select(0, positions)
            output = reference(input_ids[None, :], input_states=initial[None, :], num_steps=32,
                               past_key_values=cache, use_cache=True, cache_position=positions)
            slot_ids = runner.req_to_token_pool.req_to_token[req.req_pool_idx, :offset + input_ids.numel()].long()
            kv = []
            for layer in range(len(native_trace)):
                refkey = layer if layer < 130 else -(layer - 129)
                nk = runner.token_to_kv_pool.get_key_buffer(layer)[slot_ids].transpose(0, 1)[None]
                nv = runner.token_to_kv_pool.get_value_buffer(layer)[slot_ids].transpose(0, 1)[None]
                rk = torch.stack(list(cache.key_cache[refkey].values()), dim=-2)
                rv = torch.stack(list(cache.value_cache[refkey].values()), dim=-2)
                new_key, new_value = native_kv_inputs[layer]
                if layer in native_kv_expected:
                    old_key, old_value = native_kv_expected[layer]
                    new_key, new_value = torch.cat((old_key, new_key), -2), torch.cat((old_value, new_value), -2)
                native_kv_expected[layer] = new_key, new_value
                kv.append({"layer": layer, "key": error(nk, rk), "value": error(nv, rv),
                           "write_key": error(nk, new_key), "write_value": error(nv, new_value)})
            layers = [dict(layer=i, **error(a, b)) for i, (a, b) in enumerate(zip(native_trace, ref_trace, strict=True))]
            record = {"step": step, "input_ids": input_ids.tolist(), "positions": positions.tolist(),
                      "native_top1": int(logits[0].argmax()),
                      "reference_top1": int(output.logits[0, -1].argmax()),
                      "logits": error(logits[0], output.logits[0, -1]), "layers": layers, "kv": kv,
                      "first_block": {name: error(value, reference_first[name])
                                      for name, value in native_first.items()}}
            trig = nb.self_attn.rotary_emb.cos_sin_cache.index_select(0, positions)
            cos, sin = trig.chunk(2, -1)
            record["rope_cache"] = error(torch.stack((cos, sin), -1),
                                          reference.freqs_cis[:, positions].reshape(input_ids.numel(), -1, 2))
            if step == 0:
                torch.save({"native": {k: v.cpu() for k, v in native_first.items()},
                            "reference": {k: v.cpu() for k, v in reference_first.items()}},
                           args.output / "first_block.pt")
            record["first_block_dtypes"] = {name: [str(value.dtype), str(reference_first[name].dtype)]
                                           for name, value in native_first.items()}
            for name, vector in (("native", logits[0]), ("reference", output.logits[0, -1])):
                values, indices = vector.float().topk(5)
                record[name + "_top5"] = {"ids": indices.tolist(), "logits": values.tolist(),
                                           "top1_margin": float(values[0] - values[1])}
            records.append(record)
            (args.output / "layers.json").write_text(json.dumps(records, indent=2))
            print(json.dumps({"step": step, "first_hidden_diff": next((r["layer"] for r in layers if not r["exact"]), None),
                              "max_hidden_error": max(r["max_abs"] for r in layers),
                              "logits": record["logits"], "first_block": record["first_block"],
                              "rope_cache": record["rope_cache"],
                              "top1": [record["native_top1"], record["reference_top1"]]}), flush=True)
            offset += input_ids.numel()
            input_ids = torch.tensor([record["reference_top1"]], device="cuda")
    for handle in handles:
        handle.remove()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
