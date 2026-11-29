"""Fixed real joined-state norm A/B; diagnostic replays never count as TPS."""
import json
import os
from pathlib import Path

import torch

from ..modeling.ouro_norm import norm_dispatch
from .ouro_core_probe import FixedState, tensor_digest
from .ouro_projection_probe import errors, state_fingerprint
from .ouro_qkv_core_probe import capture_functions, time_controls


class OuroNormCoreProbe:
    def __init__(self, joint, directory):
        if joint.pack_metadata or joint.check:
            raise ValueError('norm probe requires unpacked metadata and CHECK=0')
        self.joint, self.root = joint, Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.limit = int(os.environ.get('LOOPAHEAD_OURO_NORM_CORE_PROBE_WIDTHS', '3'))
        self.repeats = int(os.environ.get('LOOPAHEAD_OURO_NORM_CORE_PROBE_REPEATS', '12'))
        if not 1 <= self.limit <= 8 or not 3 <= self.repeats <= 40:
            raise ValueError('norm probe widths/repeats outside bounded range')
        self.eviction = torch.zeros(64 * 1024 * 1024, dtype=torch.uint8,
                                   device=joint.graph.input_ids.device)
        self.seen = set()
        self.report = dict(diagnostic_only=True, timing_eligible=False, widths=[],
            protocol='Actual live joined rows and checkpoint weights; restore identical '
                'hidden/KV/mapping/allocator inputs before every replay. Alternate native, '
                'post-only, and two-consumer norm fusion. All physical layers, inline IO, '
                'attention and KV writes retained. Restore, 64MiB read/write eviction and '
                'launch guard excluded from GPU timing; compare every layer and written KV.')

    @torch.inference_mode()
    def run(self, request, pending, source, state_slots, reserved):
        key = (source.normal, source.tree)
        if key in self.seen or len(self.seen) >= self.limit or pending.tree.node_count < 2:
            return
        torch.cuda.synchronize()
        saved = FixedState(self.joint, source, state_slots, [*reserved, *pending.reserved])
        fingerprint = state_fingerprint(saved)
        blocks = self.joint.graph.model_runner.model.recurrent_executor.blocks
        packet = dict(normal_rows=source.normal, physical_tree_rows=source.tree,
            real_nodes=pending.tree.node_count, combined_rows=sum(key), prefix=pending.prefix,
            state_sha256=fingerprint, layer_hidden=[], outputs=[], core=[])
        controls, ref_layers, ref_written, hooks = {}, None, None, []
        try:
            for mode in ('off', 'post', 'both'):
                saved.restore()
                layers = {}
                for layer, block in enumerate(blocks):
                    def store(_, args, output, layer=layer):
                        layers[layer] = output.clone()
                    hooks.append(block.register_forward_hook(store))
                with norm_dispatch(blocks, mode):
                    self.joint._run(source, 'joined')
                    torch.cuda.synchronize()
                    for hook in hooks:
                        hook.remove()
                    hooks.clear()
                    if ref_layers is None:
                        ref_layers = layers
                    for layer in range(len(blocks)):
                        item = errors(layers[layer], ref_layers[layer])
                        packet['layer_hidden'].append(dict(mode=mode, layer=layer, **item))
                        if not item['exact'] or not item['finite']:
                            raise RuntimeError(f'norm {mode} changed layer {layer} hidden')
                    controls.update(capture_functions(
                        {mode: lambda: self.joint._run(source, 'joined')}, saved.restore))
                written = [source.hidden.clone(), *(buffer.index_select(0, saved.kv_ids).clone()
                    for buffer, _ in saved.kv)]
                if ref_written is None:
                    ref_written = written
                comparison = [errors(a, b) for a, b in zip(written, ref_written, strict=True)]
                packet['outputs'].append(dict(mode=mode, sha256=tensor_digest(written),
                    hidden=comparison[0], kv_all_exact=all(r['exact'] for r in comparison[1:]),
                    kv_max_abs=max(r['max_abs'] for r in comparison[1:])))
                if not all(r['exact'] and r['finite'] for r in comparison):
                    raise RuntimeError(f'norm {mode} changed whole-core hidden/KV')
            packet['core'] = time_controls(controls, self.eviction,
                                          restore=saved.restore, repeats=self.repeats)
            # Profiling would perturb later live-state timings. Kernel counts
            # follow from the explicit two-to-one dispatch, not an unmeasured
            # profiler trace or a single-kernel speedup extrapolation.
            packet['fused_pairs_per_core'] = {'off': 0, 'post': len(blocks), 'both': 2 * len(blocks)}
        finally:
            for hook in hooks:
                hook.remove()
            saved.restore()
            torch.cuda.synchronize()
            actual = FixedState(self.joint, source, state_slots, [*reserved, *pending.reserved])
            packet['live_state_restored_exact'] = state_fingerprint(actual) == fingerprint
            if not packet['live_state_restored_exact']:
                raise RuntimeError('norm probe corrupted live state/KV')
            self.report['widths'].append(packet)
            temporary = self.root / 'norm_core.json.tmp'
            temporary.write_text(json.dumps(self.report, indent=2))
            temporary.replace(self.root / 'norm_core.json')
        self.seen.add(key)
