"""Diagnostic paired full-tree/singleton-root K cost at real live widths.

No model-loop or normal row is removed. Private graph inputs and attention
scratch are captured at startup; each timed replay restores all live state.
The singleton control is a q1 core COST reference, not an output generator.
"""
import hashlib
import json
import os
from pathlib import Path
import statistics

import torch
from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend

from .joint_core_cost_probe import FixedKState, private_cycle
from .metadata import payload_views
from .tree_cost_admission import context_bucket
from ..modeling.contracts import recurrence_count


def cost_identity(graph, stride):
    path = Path(graph.model_runner.server_args.model_path).resolve()
    return dict(model_path=str(path), model_config_sha256=hashlib.sha256((path / 'config.json').read_bytes()).hexdigest(),
        S=recurrence_count(graph.model_runner.model.config), K=stride,
        gpu=torch.cuda.get_device_properties(graph.input_ids.device).name,
        capability=list(torch.cuda.get_device_capability(graph.input_ids.device)),
        numeric_env={key: value for key, value in os.environ.items()
            if key.startswith(('LOOPAHEAD_RAVEN_', 'LOOPAHEAD_OLMO_', 'LOOPAHEAD_CAUSAL_GROUP_'))
            and not key.startswith(('LOOPAHEAD_RAVEN_TREE_COST_', 'LOOPAHEAD_RAVEN_JOINT_COST_'))})


class RavenTreeCostProbe:
    def __init__(self, cycle, directory):
        if cycle.check or cycle.joint.check or cycle.joint.mode != 'joined':
            raise ValueError('tree cost probe requires joined K and other CHECK=0')
        self.cycle, self.graph, self.root = cycle, cycle.graph, Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.limit = int(os.environ.get('LOOPAHEAD_RAVEN_TREE_COST_LIMIT', '12'))
        self.repeats = int(os.environ.get('LOOPAHEAD_RAVEN_TREE_COST_REPEATS', '3'))
        if not 1 <= self.limit <= 64 or not 3 <= self.repeats <= 20:
            raise ValueError('bounded tree cost probe limits required')
        self.identity = cost_identity(self.graph, cycle.stride)
        self.backend = FullCudaGraphBackend(self.graph)
        self.shapes, self.keys, self.cells = {}, {}, []
        # Root-only controls use the existing singleton q1 arena shape but
        # retain the full control's NORMAL rows. No shared writable scratch.
        for key, source in cycle.shapes.items():
            n, t = key
            if t == 1 or (n, 1) not in cycle.shapes:
                continue
            for mode, original in [('tree', source), ('root', cycle.shapes[n, 1])]:
                target = private_cycle(original)
                graph_key = ShapeKey(size=n + (t if mode == 'tree' else 1),
                    variant_label=f'tree_cost_{n}_{t}_{mode}')
                with graph_capture() as context:
                    with self.backend.capture_session(context.stream):
                        target.steps[0].attn.init_forward_metadata_out_graph(target.steps[0].batch, in_capture=True)
                        self.backend.capture_one(graph_key, lambda target=target: cycle._run(target))
                self.shapes[n, t, mode], self.keys[n, t, mode] = target, graph_key

    @staticmethod
    def prepare_root(saved, target):
        saved.restore()
        n = saved.n
        for source, dest in zip(saved.source.steps, target.steps, strict=True):
            values, original = payload_views(source.payload, n + saved.t)
            small, small_original = payload_views(dest.payload, n + 1)
            small.copy_(values[:, :n + 1])
            small_original.copy_(original[:n + 1])
            dest.cache.copy_(source.cache[:n + 1])
            dest.prefix.copy_(source.prefix)
        first = target.steps[0]
        first.tree_hidden.copy_(saved.inputs['tree_hidden'][:1])
        first.tree_injected.copy_(saved.inputs['tree_injected'][:1])
        first.ancestors.zero_()
        first.sums.zero_()
        first.sums[1:].fill_(1)  # The root MUST attend its own appended KV.

    @torch.inference_mode()
    def run(self, request, pending, source, state_slots, reserved, records, start_stages):
        n, t = source.steps[0].normal, source.steps[0].tree
        signature = n, t, context_bucket(pending.prefix)
        if ((n, t, 'tree') not in self.shapes or len(self.cells) >= self.limit
                or any(tuple(row['signature']) == signature for row in self.cells)):
            return
        torch.cuda.synchronize()
        saved = FixedKState(self.graph, source, state_slots, reserved, records)
        before = saved.live_digest()
        observations = {'root': [], 'tree': []}
        common_hidden, common_kv = {}, {}
        root_ids = torch.tensor([slot for offset in range(saved.K)
            for slot in [*reserved[offset*n:(offset+1)*n], records[offset][-1][0]]],
            device=source.payload.device, dtype=torch.long)
        try:
            for round_id in range(3):
                for mode in ('root', 'tree') if round_id % 2 == 0 else ('tree', 'root'):
                    target = self.shapes[n, t, mode]
                    samples = []
                    for sample in range(self.repeats + 1):
                        if mode == 'tree':
                            saved.prepare(target)
                        else:
                            self.prepare_root(saved, target)
                        torch.cuda.synchronize()
                        start, done = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                        torch.cuda._sleep(8_000_000)
                        start.record()
                        self.backend.replay(self.keys[n, t, mode], target.steps[-1].batch)
                        done.record()
                        done.synchronize()
                        if sample:
                            samples.append(start.elapsed_time(done))
                    observations[mode].append(statistics.median(samples))
                    first = target.steps[0]
                    common_hidden[mode] = first.hidden[:n + 1].clone()
                    common_kv[mode] = [buffer.index_select(0, root_ids).clone() for buffer, _ in saved.kv]
                    if not all(bool(value.isfinite().all()) for value in
                               [common_hidden[mode], *common_kv[mode]]):
                        raise RuntimeError('nonfinite tree cost control state')
        finally:
            saved.restore()
            torch.cuda.synchronize()
            restored = saved.live_digest() == before
            if not restored:
                raise RuntimeError('tree cost probe corrupted live state')
        hidden_error = float((common_hidden['root'].float() - common_hidden['tree'].float()).abs().max())
        kv_error = max(float((a.float() - b.float()).abs().max())
            for a, b in zip(common_kv['root'], common_kv['tree'], strict=True))
        self.cells.append(dict(signature=list(signature), normal=n, tree=t,
            prefix_upper=signature[-1], prefix=pending.prefix, start_stages=list(start_stages),
            live_input_sha256=before, live_state_restored_exact=restored,
            common_hidden_max_error=hidden_error, common_KV_max_error=kv_error,
            root_ms=observations['root'], tree_ms=observations['tree'],
            root_lower_ms=min(observations['root']), tree_upper_ms=max(observations['tree']),
            rounds=3, samples_per_round=self.repeats))
        self.flush()

    def flush(self):
        (self.root / 'tree_cost.json').write_text(json.dumps(dict(schema='raven_tree_cost_v1',
            diagnostic_only=True, timing_eligible=False, identity=self.identity, costs=self.cells,
            protocol='Same live normal/root hidden and K-role metadata. Private full-tree/singleton graphs, '
                'three alternating rounds. Restoring live mappings/hidden/KV/allocator and enqueue guard '
                'are outside event timing. Costs cover q1 core K only, not CPU staging/pre/post.'), indent=2))
