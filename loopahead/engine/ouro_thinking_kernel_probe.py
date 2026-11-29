"""Live 8-node Thinking joint widths: projections and complete core, not TPS.

Keep every candidate, row, loop, attention and KV write. Each candidate starts
from the same private input/hidden/KV snapshot. Operator gains do not authorize
an output-ID equality claim; split-K errors are reported explicitly.
"""
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from ..modeling.ouro_projection import projection_dispatch
from ..modeling.skinny_gemm import skinny_linear
from .ouro_core_probe import FixedState, tensor_digest
from .ouro_projection_probe import errors, state_fingerprint
from .ouro_qkv_core_probe import capture_functions, time_controls


class OuroThinkingKernelProbe:
    def __init__(self, joint, directory):
        if (joint.pack_metadata or joint.check
                or os.environ.get('LOOPAHEAD_OURO_PROJECTION_KERNEL', 'off') != 'off'):
            raise ValueError('Thinking kernel probe needs native projection and CHECK=0')
        self.joint, self.root = joint, Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.limit = int(os.environ.get('LOOPAHEAD_OURO_THINKING_KERNEL_PROBE_WIDTHS', '3'))
        self.repeats = int(os.environ.get('LOOPAHEAD_OURO_THINKING_KERNEL_PROBE_REPEATS', '8'))
        if not 1 <= self.limit <= 8 or not 3 <= self.repeats <= 40:
            raise ValueError('Thinking kernel probe bounds exceeded')
        self.eviction = torch.zeros(64*1024*1024, dtype=torch.uint8,
                                   device=joint.graph.input_ids.device)
        self.seen = set()
        self.report = dict(diagnostic_only=True, timing_eligible=False, widths=[],
            protocol='Actual ordinary plus 8-node tree core inputs and real checkpoint weights. '
                'No padding/pruning, no loops removed, inline IO retained. Native vs '
                'QKV-only/balanced narrow projections, N tiles 64/128, complete core '
                'and first-layer operands. One CUDA-graph replay/event, alternating '
                'order; input restore, 64MiB L2 eviction proxy and launch guard untimed.')

    @torch.inference_mode()
    def run(self, request, pending, source, state_slots, reserved):
        key = source.normal, source.tree
        if (key in self.seen or len(self.seen) >= self.limit or source.tree != 8
                or pending.tree.node_count < 2 or not 1 <= sum(key) <= 16):
            return
        torch.cuda.synchronize()
        saved = FixedState(self.joint, source, state_slots, [*reserved, *pending.reserved])
        fingerprint = state_fingerprint(saved)
        blocks = self.joint.graph.model_runner.model.recurrent_executor.blocks
        packet = dict(normal_rows=source.normal, physical_tree_rows=source.tree,
            real_nodes=pending.tree.node_count, combined_rows=sum(key), prefix=pending.prefix,
            state_sha256=fingerprint, layer_hidden=[], outputs=[], core=[], operators=[])
        controls, ref_layers, ref_written, operands, hooks = {}, None, None, {}, []
        variants = [('native', 'native', 128), ('qkv128', 'qkv', 128),
                    ('qkv64', 'qkv', 64), ('balanced128', 'balanced', 128),
                    ('balanced64', 'balanced', 64)]
        try:
            for variant, policy, cols in variants:
                saved.restore()
                layers = {}
                for layer, block in enumerate(blocks):
                    def store(_, args, output, layer=layer):
                        layers[layer] = output.clone()
                    hooks.append(block.register_forward_hook(store))
                if variant == 'native':
                    for kind, module in (('qkv', blocks[0].self_attn.qkv_proj),
                            ('o', blocks[0].self_attn.o_proj), ('gate_up', blocks[0].mlp.gate_up_proj),
                            ('down', blocks[0].mlp.down_proj)):
                        def collect(module, args, kind=kind):
                            operands[kind] = args[0].clone(), module.weight
                        hooks.append(module.register_forward_pre_hook(collect))
                with projection_dispatch(blocks, policy, cols=cols):
                    self.joint._run(source, 'joined')
                    torch.cuda.synchronize()
                    for hook in hooks:
                        hook.remove()
                    hooks.clear()
                    if ref_layers is None:
                        ref_layers = layers
                    for layer in range(len(blocks)):
                        item = errors(layers[layer], ref_layers[layer])
                        packet['layer_hidden'].append(dict(variant=variant, layer=layer, **item))
                        if not item['finite']:
                            raise RuntimeError(f'{variant} nonfinite layer {layer}')
                    controls.update(capture_functions(
                        {variant: lambda: self.joint._run(source, 'joined')}, saved.restore))
                written = [source.hidden.clone(), *(buffer.index_select(0, saved.kv_ids).clone()
                    for buffer, _ in saved.kv)]
                if ref_written is None:
                    ref_written = written
                comparison = [errors(a, b) for a, b in zip(written, ref_written, strict=True)]
                packet['outputs'].append(dict(variant=variant, sha256=tensor_digest(written),
                    hidden=comparison[0], kv_all_exact=all(r['exact'] for r in comparison[1:]),
                    kv_max_abs=max(r['max_abs'] for r in comparison[1:]),
                    kv_relative_rms_max=max(r['relative_rms'] for r in comparison[1:])))
                if not all(r['finite'] for r in comparison):
                    raise RuntimeError(f'{variant} nonfinite written KV')
            packet['core'] = time_controls(controls, self.eviction,
                                          restore=saved.restore, repeats=self.repeats)
            for kind, (x, weight) in operands.items():
                functions = {'native': lambda x=x, weight=weight: F.linear(x, weight)}
                for cols in (64, 128):
                    for split in (1, 2, 4):
                        functions[f'n{cols}_split{split}'] = lambda x=x, w=weight, c=cols, s=split: skinny_linear(
                            x, w, splits=s, block_cols=c)
                op_controls = capture_functions(functions)
                results = {name: output.clone() for name, (_, output) in op_controls.items()}
                oracle = F.linear(x.float(), weight.float())
                packet['operators'].append(dict(kind=kind, shape=list(x.shape),
                    weight_shape=list(weight.shape), activation_sha256=tensor_digest([x]),
                    errors_vs_native={n: errors(v, results['native']) for n, v in results.items()},
                    errors_vs_fp32={n: errors(v, oracle) for n, v in results.items()},
                    timings=time_controls(op_controls, self.eviction, repeats=self.repeats)))
        finally:
            for hook in hooks:
                hook.remove()
            saved.restore()
            torch.cuda.synchronize()
            actual = FixedState(self.joint, source, state_slots, [*reserved, *pending.reserved])
            packet['live_state_restored_exact'] = state_fingerprint(actual) == fingerprint
            self.report['widths'].append(packet)
            temporary = self.root / 'thinking_kernels.json.tmp'
            temporary.write_text(json.dumps(self.report, indent=2))
            temporary.replace(self.root / 'thinking_kernels.json')
            if not packet['live_state_restored_exact']:
                raise RuntimeError('Thinking projection probe corrupted live state/KV')
        self.seen.add(key)
