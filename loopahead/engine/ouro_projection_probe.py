"""Real live joint-core operands, unchanged candidates, diagnostic timings only.

No random weights or artificial row padding. Sample a few actual joint widths,
restore all live hidden/KV/allocator inputs afterwards, and never install a
candidate in the model. CUDA-graph repetition amortizes CPU launch overhead.
"""
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from .ouro_core_probe import FixedState, tensor_digest, timing_summary


def errors(actual, reference):
    a, r = actual.float(), reference.float()
    difference = a-r
    return dict(exact=torch.equal(actual, reference), finite=bool(torch.isfinite(a).all()),
        max_abs=float(difference.abs().max()),
        relative_rms=float(difference.square().mean().sqrt()/r.square().mean().sqrt().clamp_min(1e-20)),
        unequal_fraction=float((actual != reference).float().mean()))


def candidate_functions(x, weight):
    from ..modeling.skinny_gemm import skinny_linear
    from ..modeling.invariant_gemm import small_invariant_mm
    choices = {'native': lambda: F.linear(x, weight)}
    for split in (1, 4, 8, 16):
        choices[f'splitk{split}'] = lambda split=split: skinny_linear(x, weight, splits=split)
    for tile in (16, 32):
        choices[f'persistent{tile}'] = lambda tile=tile: small_invariant_mm(x, weight.T, block_rows=tile)
    return choices


def benchmark_functions(functions, *, inner=16, repeats=12):
    """All kernels compiled and graph-captured before alternating timing rounds."""
    graphs, outputs = {}, {}
    for name, fn in functions.items():
        for _ in range(3): fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(inner): output = fn()
        graph.replay()
        torch.cuda.synchronize()
        graphs[name], outputs[name] = graph, output.clone()
    samples = {name: [] for name in graphs}
    for repeat in range(repeats):
        order = list(graphs)
        if repeat % 2: order.reverse()
        for name in order:
            start, done = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda._sleep(8_000_000)
            start.record()
            graphs[name].replay()
            done.record()
            done.synchronize()
            samples[name].append(start.elapsed_time(done)/inner)
    return {name: timing_summary(values) for name, values in samples.items()}, outputs


def state_fingerprint(saved):
    return tensor_digest([saved.bank, saved.tokens, saved.positions, saved.rows, saved.ring,
        saved.tree, saved.hidden, saved.cache, saved.payload, saved.ancestors, saved.sums,
        saved.prefix, *(value for _, value in saved.kv)])


class OuroProjectionProbe:
    def __init__(self, joint, directory):
        if joint.inline_pre or joint.inline_post or joint.pack_metadata or joint.check:
            raise ValueError('projection probe requires separate IO, unpacked inputs and CHECK=0')
        self.joint, self.root = joint, Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.limit = int(os.environ.get('LOOPAHEAD_OURO_PROJECTION_PROBE_WIDTHS', '3'))
        if not 1 <= self.limit <= 8: raise ValueError('probe widths must be 1..8')
        self.seen, self.histogram = set(), {}
        self.report = dict(diagnostic_only=True, timing_eligible=False,
            protocol='Actual live joint rows, real checkpoint weights; no row padding, node pruning or model kernel replacement. Alternating graph timings with launch guard; 16 repetitions per graph, 12 rounds. All live state restored exactly.',
            widths=[], histogram=self.histogram)

    @torch.inference_mode()
    def run(self, request, pending, source, state_slots, reserved):
        key = (source.normal, source.tree)
        label = f'{key[0]}+{key[1]}'
        self.histogram[label] = self.histogram.get(label, 0)+1
        if (key in self.seen or len(self.seen) >= self.limit
                or source.tree != 16 or pending.tree.node_count < 4):
            self._write()
            return
        torch.cuda.synchronize()
        saved = FixedState(self.joint, source, state_slots, [*reserved, *pending.reserved])
        digest = state_fingerprint(saved)
        modules = self.joint.graph.model_runner.model.recurrent_executor.blocks
        operands, hooks = {}, []
        layer_ids = sorted({0, len(modules)//2, len(modules)-1})
        def collect(name, module):
            def hook(_, args): operands[name] = (args[0].clone(), module)
            hooks.append(module.register_forward_pre_hook(hook))
        for layer in layer_ids:
            block = modules[layer]
            for name, module in (('qkv', block.self_attn.qkv_proj), ('o', block.self_attn.o_proj),
                    ('gate_up', block.mlp.gate_up_proj), ('down', block.mlp.down_proj),
                    ('silu', block.mlp.act_fn), ('input_norm', block.input_layernorm)):
                collect(f'{layer}:{name}', module)
        packet = dict(normal_rows=source.normal, physical_tree_rows=source.tree,
            real_tree_nodes=pending.tree.node_count, combined_rows=sum(key), prefix=pending.prefix,
            state_sha256=digest, projections=[], pointwise=[])
        try:
            # Eager execution of the exact production callable installs the
            # live attention metadata and exposes operands; no CUDA capture
            # hooks with stale/default activation values are involved.
            self.joint._run(source, 'joined')
            torch.cuda.synchronize()
            for hook in hooks: hook.remove()
            hooks.clear()
            for name, (x, module) in operands.items():
                layer, kind = name.split(':')
                record = dict(layer=int(layer), kind=kind, shape=list(x.shape), stride=list(x.stride()),
                    activation_sha256=tensor_digest([x]))
                if kind in ('silu', 'input_norm'):
                    functions = {'native': lambda x=x, module=module: module(x)}
                    if kind == 'silu':
                        from ..modeling.ouro_pointwise import ouro_silu_mul
                        functions['fused_rounding'] = lambda x=x: ouro_silu_mul(x)
                    timings, outputs = benchmark_functions(functions)
                    record.update(timings_ms=timings, errors_vs_native={k: errors(v, outputs['native']) for k,v in outputs.items()},
                        dispatch=str(module._forward_method))
                    packet['pointwise'].append(record)
                    continue
                weight = module.weight
                if (getattr(module, 'tp_size', None) != 1 or module.bias is not None
                        or x.dtype != torch.bfloat16 or weight.dtype != x.dtype):
                    raise ValueError('real projection probe supports unquantized BF16 TP1 without bias')
                original = module(x)[0]
                native = F.linear(x, weight)
                if not torch.equal(original, native):
                    raise RuntimeError('native F.linear differs from actual model projection')
                oracle = F.linear(x.float(), weight.float())
                timings, outputs = benchmark_functions(candidate_functions(x, weight))
                record.update(weight_shape=list(weight.shape), timings_ms=timings,
                    errors_vs_native={k: errors(v, native) for k,v in outputs.items()},
                    errors_vs_fp32={k: errors(v, oracle) for k,v in outputs.items()})
                packet['projections'].append(record)
        finally:
            for hook in hooks: hook.remove()
            saved.restore()
            torch.cuda.synchronize()
            actual = FixedState(self.joint, source, state_slots, [*reserved, *pending.reserved])
            packet['live_state_restored_exact'] = state_fingerprint(actual) == digest
            if not packet['live_state_restored_exact']:
                raise RuntimeError('projection probe corrupted live inputs/KV')
        self.seen.add(key)
        self.report['widths'].append(packet)
        self._write()

    def _write(self):
        path = self.root/'projection_kernels.json'
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(self.report, indent=2))
        temporary.replace(path)
