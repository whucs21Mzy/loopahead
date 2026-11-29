"""Restored live whole-core and real RoPE operand controls; never a TPS arm."""
from contextlib import contextmanager
import json
import os
from pathlib import Path

import torch

from ..modeling.ouro_rope import native_compatible_dispatch
from ..modeling.ouro_rope_kv import fused_rope_kv_forward
from .ouro_core_probe import FixedState, tensor_digest
from .ouro_projection_probe import errors, state_fingerprint
from .ouro_qkv_core_probe import capture_functions, time_controls


@contextmanager
def rope_dispatch(blocks, fused, kv=False):
    # RoPE factory may share the same module between all physical layers.
    modules = {id(b.self_attn.rotary_emb):b.self_attn.rotary_emb for b in blocks}.values()
    saved = [(m,m._forward_method) for m in modules]
    attention = [(b.self_attn,b.self_attn.forward) for b in blocks]
    try:
        for module, _ in saved:
            if not module.is_neox_style or module.rotary_dim != module.head_size:
                raise ValueError('RoPE probe requires full NeoX rotation')
            module._forward_method = (native_compatible_dispatch(module, module.forward_native)
                                      if fused else module.forward_native)
        if kv:
            for module, original in attention:
                module.forward = fused_rope_kv_forward(module,original)
        yield
    finally:
        for module, original in saved:
            module._forward_method = original
        for module, original in attention:
            module.forward = original


class OuroRopeCoreProbe:
    def __init__(self, joint, directory):
        if joint.inline_pre or joint.inline_post or joint.pack_metadata or joint.check:
            raise ValueError('RoPE probe needs separate IO, unpacked metadata and CHECK=0')
        self.joint, self.root = joint, Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.limit = int(os.environ.get('LOOPAHEAD_OURO_ROPE_CORE_PROBE_WIDTHS', '3'))
        if not 1 <= self.limit <= 4:
            raise ValueError('RoPE probe widths must be 1..4')
        self.eviction = torch.zeros(64*1024*1024, dtype=torch.uint8, device=joint.graph.input_ids.device)
        self.seen, self.profile_tasks = set(), []
        self.report = dict(diagnostic_only=True, timing_eligible=False, widths=[], profiles=[],
            protocol='Fixed live inputs/state; native vs native-rounding fused RoPE, unchanged model weights, tree budget and attention. Single full-core replay, alternating order and 64MiB L2 eviction; restore/eviction/guard outside timing. All profiling deferred until all widths timed.')

    @torch.inference_mode()
    def run(self, request, pending, source, state_slots, reserved):
        key = (source.normal, source.tree)
        if key in self.seen or len(self.seen) >= self.limit or source.tree != 16 or pending.tree.node_count < 4:
            return
        torch.cuda.synchronize()
        saved = FixedState(self.joint, source, state_slots, [*reserved, *pending.reserved])
        fingerprint = state_fingerprint(saved)
        blocks = self.joint.graph.model_runner.model.recurrent_executor.blocks
        layer_ids = sorted({0, len(blocks)//2, len(blocks)-1})
        packet = dict(normal_rows=source.normal, tree_rows=source.tree,
            real_nodes=pending.tree.node_count, prefix=pending.prefix, input_sha256=fingerprint,
            layers=[], outputs=[], rope=[])
        controls, ref_layers, ref_written, operands, hooks = {}, None, None, {}, []
        try:
            for variant in ('native','fused','fused_kv'):
                fused = variant != 'native'
                saved.restore()
                layers = {}
                for layer, block in enumerate(blocks):
                    def hidden_hook(_, args, output, layer=layer): layers[layer] = output.clone()
                    hooks.append(block.register_forward_hook(hidden_hook))
                    if not fused and layer in layer_ids:
                        # QKV projection modules are per-layer, whereas the
                        # factory's RoPE may be shared. Hook the actual layer,
                        # not a shared RoPE whose last invocation overwrites
                        # all three supposedly different layer samples.
                        attn = block.self_attn
                        def qkv_hook(module,args,output,layer=layer,attn=attn):
                            q,k,_ = output[0].split((attn.q_size,attn.kv_size,attn.kv_size),-1)
                            operands[layer] = (attn.rotary_emb, source.batch.positions.clone(),q.clone(),k.clone())
                        hooks.append(attn.qkv_proj.register_forward_hook(qkv_hook))
                with rope_dispatch(blocks, fused, kv=variant=='fused_kv'):
                    self.joint._run(source, 'joined')
                    torch.cuda.synchronize()
                    for hook in hooks: hook.remove()
                    hooks.clear()
                    if ref_layers is None: ref_layers = layers
                    for layer in range(len(blocks)):
                        record = errors(layers[layer], ref_layers[layer])
                        packet['layers'].append(dict(variant=variant, layer=layer, **record))
                        if not record['exact']: raise RuntimeError('RoPE changed whole-core layer hidden')
                    controls.update(capture_functions({variant: lambda: self.joint._run(source, 'joined')}, saved.restore))
                written = [source.hidden.clone(), *(buffer.index_select(0,saved.kv_ids).clone() for buffer,_ in saved.kv)]
                if ref_written is None: ref_written = written
                comparison = [errors(a,b) for a,b in zip(written,ref_written)]
                packet['outputs'].append(dict(variant=variant, sha256=tensor_digest(written),
                    hidden=comparison[0], kv_all_exact=all(r['exact'] for r in comparison[1:])))
                if not all(r['exact'] and r['finite'] for r in comparison):
                    raise RuntimeError('RoPE changed whole-core hidden/KV')
            packet['core'] = time_controls(controls, self.eviction, restore=saved.restore)
            for layer, (module, pos, q, k) in operands.items():
                fast = native_compatible_dispatch(module, module.forward_native)
                fns = dict(native=lambda module=module,pos=pos,q=q,k=k: module.forward_native(pos,q,k),
                           fused=lambda fast=fast,pos=pos,q=q,k=k: fast(pos,q,k))
                graphs = capture_functions(fns)
                refs = graphs['native'][1]
                checks = [errors(a,b) for a,b in zip(graphs['fused'][1],refs)]
                if not all(r['exact'] for r in checks): raise RuntimeError('RoPE operand Q/K mismatch')
                packet['rope'].append(dict(layer=layer, q_shape=list(q.shape), errors=checks,
                    measurements=time_controls(graphs,self.eviction)))
                if not self.seen and layer == layer_ids[0]:
                    self.profile_tasks.extend((name,graph,pos,q,k,output) for name,(graph,output) in graphs.items())
            if len(self.seen)+1 == self.limit:
                # Only profile the CURRENT saved state, after ALL timing
                # widths. Earlier physical slots can already have new owners.
                # Never replay an old whole-core graph into live later slots.
                for name,(graph,output) in controls.items():
                    saved.restore()
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                           torch.profiler.ProfilerActivity.CUDA]) as profile:
                        graph.replay()
                        torch.cuda.synchronize()
                    path=self.root/('core_'+name+'.trace.json')
                    profile.export_chrome_trace(str(path))
                    kernels=[e for e in json.loads(path.read_text())['traceEvents']
                             if e.get('cat')=='kernel' and e.get('ph')=='X']
                    self.report['profiles'].append(dict(variant='core_'+name,
                        kernel_calls=len(kernels),total_us=sum(e['dur'] for e in kernels),
                        index_store_kernels=sum('index_put_kernel' in e['name'] for e in kernels),
                        rope_kernels=sum('_neox_rope' in e['name'] for e in kernels),trace=str(path)))
        finally:
            for hook in hooks: hook.remove()
            saved.restore()
            torch.cuda.synchronize()
            packet['live_state_restored_exact'] = state_fingerprint(
                FixedState(self.joint,source,state_slots,[*reserved,*pending.reserved])) == fingerprint
            if not packet['live_state_restored_exact']: raise RuntimeError('RoPE probe failed state restoration')
        self.seen.add(key)
        self.report['widths'].append(packet)
        if len(self.seen) == self.limit:
            for name, graph, *keepalive in self.profile_tasks:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                       torch.profiler.ProfilerActivity.CUDA]) as profile:
                    graph.replay()
                    torch.cuda.synchronize()
                path = self.root / (name+'.trace.json')
                profile.export_chrome_trace(str(path))
                kernels = [e for e in json.loads(path.read_text())['traceEvents']
                           if e.get('cat')=='kernel' and e.get('ph')=='X']
                self.report['profiles'].append(dict(variant=name,kernel_calls=len(kernels),
                    total_us=sum(e['dur'] for e in kernels), trace=str(path)))
            self.profile_tasks.clear()
        temporary = self.root/'rope_core.json.tmp'
        temporary.write_text(json.dumps(self.report,indent=2))
        temporary.replace(self.root/'rope_core.json')
