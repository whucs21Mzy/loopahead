"""Fixed live state, real QKV operands and whole-core cache-eviction controls.

Diagnostic only: never count its decode TPS. It restores all owned KV/state
and every temporary module hook before the real pipeline replay resumes.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
from types import MethodType

import torch

from ..modeling.skinny_gemm import skinny_linear
from .ouro_core_probe import FixedState, tensor_digest, timing_summary
from .ouro_projection_probe import errors, state_fingerprint


def qkv_functions(x, weight):
    import torch.nn.functional as F
    return dict(native=lambda: F.linear(x, weight),
        legacy=lambda: skinny_linear(x, weight, splits=1, single_pass=False),
        single=lambda: skinny_linear(x, weight, splits=1, single_pass=True))


@contextmanager
def qkv_dispatch(blocks, variant):
    if variant not in ('native', 'legacy', 'single'):
        raise ValueError('unknown QKV diagnostic variant')
    originals = [(block.self_attn.qkv_proj, block.self_attn.qkv_proj.forward) for block in blocks]
    try:
        if variant != 'native':
            for module, original in originals:
                if (module.tp_size != 1 or module.bias is not None
                        or type(module.quant_method).__name__ != 'UnquantizedLinearMethod'):
                    raise ValueError('QKV probe requires unquantized BF16 TP1 without bias')
                def forward(self, x, *args, _original=original, **kwargs):
                    if (not args and not kwargs and x.ndim == 2 and 17 <= x.shape[0] <= 32
                            and x.is_cuda and x.dtype == self.weight.dtype == torch.bfloat16
                            and x.is_contiguous() and self.weight.is_contiguous()):
                        return skinny_linear(x, self.weight, splits=1, single_pass=variant=='single'), None
                    return _original(x, *args, **kwargs)
                module.forward = MethodType(forward, module)
        yield
    finally:
        for module, original in originals:
            module.forward = original


def capture_functions(functions, restore=None):
    controls = {}
    for name, fn in functions.items():
        for _ in range(2):
            if restore: restore()
            fn()
            torch.cuda.synchronize()
        if restore: restore()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph): output = fn()
        if restore: restore()
        graph.replay()
        torch.cuda.synchronize()
        controls[name] = (graph, output)
    return controls


def time_controls(controls, eviction, *, restore=None, repeats=12):
    """One replay per event span. Eviction/restore/launch guard are untimed."""
    records = []
    for regime in ('no_explicit_eviction', 'l2_evicted'):
        gpu = {name: [] for name in controls}
        host = {name: [] for name in controls}
        flush = {name: [] for name in controls}
        for repeat in range(repeats):
            order = list(controls)
            if repeat % 2: order.reverse()
            for name in order:
                if restore: restore()
                torch.cuda.synchronize()
                flush_start, flush_done = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                flush_start.record()
                if regime=='l2_evicted':
                    # Read AND write more than L2. cudaMemset alone may bypass
                    # the cache; this is a controlled L2-eviction proxy, not a
                    # claim that all layers of a multi-GB model can be hot.
                    eviction.add_(1)
                flush_done.record()
                guard, start, done = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                guard.record()
                torch.cuda._sleep(8_000_000)
                start.record()
                issued = time.perf_counter()
                controls[name][0].replay()
                launched = (time.perf_counter()-issued)*1000
                done.record()
                done.synchronize()
                if guard.elapsed_time(start) <= launched:
                    raise RuntimeError('launch guard failed to exclude host submission')
                gpu[name].append(start.elapsed_time(done))
                host[name].append(launched)
                flush[name].append(flush_start.elapsed_time(flush_done))
        for name in controls:
            records.append(dict(variant=name,cache_regime=regime,
                gpu_ms=timing_summary(gpu[name]),enqueue_host_ms=timing_summary(host[name]),
                untimed_eviction_ms=timing_summary(flush[name])))
    return records


class OuroQKVCoreProbe:
    def __init__(self, joint, directory):
        if (joint.inline_pre or joint.inline_post or joint.pack_metadata or joint.check
                or os.environ.get('LOOPAHEAD_OURO_PROJECTION_KERNEL', 'off') != 'off'):
            raise ValueError('QKV core probe requires native projection, separate IO and CHECK=0')
        self.joint, self.root = joint, Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.limit = int(os.environ.get('LOOPAHEAD_OURO_QKV_CORE_PROBE_WIDTHS', '3'))
        self.repeats = int(os.environ.get('LOOPAHEAD_OURO_QKV_CORE_PROBE_REPEATS', '12'))
        if not 1 <= self.limit <= 8 or not 3 <= self.repeats <= 40:
            raise ValueError('QKV probe widths/repeats outside bounded diagnostic range')
        device = joint.graph.input_ids.device
        self.eviction = torch.zeros(64*1024*1024, dtype=torch.uint8, device=device)
        self.seen, self.histogram, self.profile_tasks = set(), {}, []
        self.report = dict(diagnostic_only=True,timing_eligible=False,
            protocol='Real live 16-row tree and ordinary rows, fixed inputs/state for every replay. Compare native QKV, legacy single split with FP32 scratch/reduce, and direct single-pass QKV. One graph replay per measurement, alternating variants; state restore, 64 MiB read/write L2 eviction and launch guard excluded. Whole core includes all layers, attention, KV writes and ordinary state staging; no recurrence skipped.',
            eviction_bytes=self.eviction.numel(),repeats=self.repeats,widths=[],histogram=self.histogram,
            profiles=[],silu_default_enabled=os.environ.get('LOOPAHEAD_OURO_FUSED_SILU','1')=='1')

    def _profile(self):
        # Defer CUPTI until ALL widths have been timed; profiler can affect
        # subsequent CUDA-graph submission. Only isolated QKV graphs here.
        for name, graph, *keepalive in self.profile_tasks:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA]) as trace:
                graph.replay()
                torch.cuda.synchronize()
            path = self.root/(name+'.trace.json')
            trace.export_chrome_trace(str(path))
            kernels = [e for e in json.loads(path.read_text())['traceEvents']
                       if e.get('cat')=='kernel' and e.get('ph')=='X']
            self.report['profiles'].append(dict(name=name,kernel_calls=len(kernels),
                kernels=[dict(name=e['name'],us=e['dur']) for e in kernels],trace=str(path)))
        self.profile_tasks.clear()

    @torch.inference_mode()
    def run(self, request, pending, source, state_slots, reserved):
        key = (source.normal,source.tree)
        label = f'{key[0]}+{key[1]}'
        self.histogram[label] = self.histogram.get(label,0)+1
        if (key in self.seen or len(self.seen)>=self.limit or source.tree!=16
                or not 17 <= sum(key) <= 32 or pending.tree.node_count<4):
            self._write()
            return
        torch.cuda.synchronize()
        saved = FixedState(self.joint,source,state_slots,[*reserved,*pending.reserved])
        fingerprint = state_fingerprint(saved)
        blocks = self.joint.graph.model_runner.model.recurrent_executor.blocks
        packet = dict(normal_rows=source.normal,physical_tree_rows=source.tree,
            real_tree_nodes=pending.tree.node_count,combined_rows=sum(key),prefix=pending.prefix,
            fixed_input_sha256=fingerprint,core=[],qkv=[],outputs=[],layer_hidden_checks=[])
        core_controls, reference, reference_layers, operands = {}, None, None, {}
        hooks = []
        layer_ids = sorted({0,len(blocks)//2,len(blocks)-1})
        try:
            for variant in ('native','legacy','single'):
                saved.restore()
                hidden = {}
                for layer, block in enumerate(blocks):
                    def save_hidden(_,args,output,layer=layer): hidden[layer]=output.clone()
                    hooks.append(block.register_forward_hook(save_hidden))
                    if variant=='native' and layer in layer_ids:
                        def save_input(module,args,layer=layer): operands[layer]=(args[0].clone(),module.weight)
                        hooks.append(block.self_attn.qkv_proj.register_forward_pre_hook(save_input))
                with qkv_dispatch(blocks,variant):
                    self.joint._run(source,'joined')
                    torch.cuda.synchronize()
                    for hook in hooks: hook.remove()
                    hooks.clear()
                    if reference_layers is None: reference_layers=hidden
                    for layer in range(len(blocks)):
                        packet['layer_hidden_checks'].append(dict(variant=variant,layer=layer,
                            **errors(hidden[layer],reference_layers[layer])))
                    controls = capture_functions({variant: lambda: self.joint._run(source,'joined')},saved.restore)
                core_controls.update(controls)
                # The final warm replay wrote all ordinary/tree destinations.
                written = [source.hidden.clone(),*(buffer.index_select(0,saved.kv_ids).clone()
                            for buffer,_ in saved.kv)]
                digest = tensor_digest(written)
                if reference is None: reference=written
                per_buffer = [errors(a,b) for a,b in zip(written,reference)]
                packet['outputs'].append(dict(variant=variant,hidden_kv_sha256=digest,
                    hidden=per_buffer[0],kv_max_abs=max(v['max_abs'] for v in per_buffer[1:]),
                    kv_all_exact=all(v['exact'] for v in per_buffer[1:]),
                    finite=all(v['finite'] for v in per_buffer)))
                if not all(v['finite'] for v in per_buffer):
                    raise RuntimeError('nonfinite hidden/KV in QKV core probe')
            if packet['outputs'][1]['hidden_kv_sha256'] != packet['outputs'][2]['hidden_kv_sha256']:
                raise RuntimeError('single-pass QKV changed legacy whole-core hidden/KV')
            packet['core'] = time_controls(core_controls,self.eviction,restore=saved.restore,repeats=self.repeats)
            for layer,(x,weight) in operands.items():
                controls = capture_functions(qkv_functions(x,weight))
                reference_x = controls['native'][1]
                values = {}
                for name,(graph,output) in controls.items():
                    graph.replay()
                    torch.cuda.synchronize()
                    values[name]=output.clone()
                if not torch.equal(values['legacy'],values['single']):
                    raise RuntimeError('single-pass QKV changed legacy projection values')
                packet['qkv'].append(dict(layer=layer,shape=list(x.shape),weight_shape=list(weight.shape),
                    activation_sha256=tensor_digest([x]),
                    errors_vs_native={name:errors(value,reference_x) for name,value in values.items()},
                    measurements=time_controls(controls,self.eviction,repeats=self.repeats)))
                if not self.seen and layer==layer_ids[0]:
                    # CUDA graphs do not own external input tensors. Keep
                    # real operands alive until deferred profiler replay.
                    self.profile_tasks.extend((f'qkv_{name}',graph,x,weight,output)
                                              for name,(graph,output) in controls.items())
        finally:
            for hook in hooks: hook.remove()
            saved.restore()
            torch.cuda.synchronize()
            actual = FixedState(self.joint,source,state_slots,[*reserved,*pending.reserved])
            packet['live_state_restored_exact'] = state_fingerprint(actual)==fingerprint
            if not packet['live_state_restored_exact']:
                raise RuntimeError('QKV core probe failed to restore live state/KV')
        self.seen.add(key)
        self.report['widths'].append(packet)
        if len(self.seen)==self.limit: self._profile()
        self._write()

    def _write(self):
        path = self.root/'qkv_cold_core.json'
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(self.report,indent=2))
        temporary.replace(path)
