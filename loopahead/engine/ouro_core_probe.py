"""Opt-in, destructive-replay-safe Ouro fixed-input core diagnostic.

Never enable this in throughput arms. Every timed replay starts from restored
hidden, KV, mapping, ring cursor and graph input. Restore is outside CUDA event
timing. Four real topological nodes are fixed; wider shapes add isolated dummy
queries, not additional candidates. Model-only graphs share production's exact
forward callable, including its partition output saves and KV writes.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

import torch
from sglang.srt.model_executor.runner.shape_key import ShapeKey

from .metadata import MetadataRow, payload_views


def width_plan(tokens, depths, mask, width, logical=4):
    if logical < 1 or width < logical or len(tokens) < logical:
        raise ValueError('invalid fixed logical/physical tree width')
    paths = []
    for node in range(logical):
        parents = [i for i, present in enumerate(mask[node]) if present]
        if not parents or parents[-1] != node or any(i >= logical for i in parents):
            raise ValueError('fixed nodes must be a topologically closed prefix')
        paths.append(parents)
    paths += [[node] for node in range(logical, width)]
    sums = [0]
    for path in paths:
        sums.append(sums[-1] + len(path))
    return dict(tokens=[*tokens[:logical], *([tokens[0]] * (width-logical))],
                depths=[*depths[:logical], *([0] * (width-logical))],
                ancestors=[path + [0] * (width-len(path)) for path in paths],
                sums=sums)


def timing_summary(samples):
    if not samples or not all(math.isfinite(x) and x >= 0 for x in samples):
        raise ValueError('finite nonnegative timing samples required')
    ordered = sorted(samples)
    return dict(samples=len(samples), median=statistics.median(samples),
                mean=statistics.mean(samples), minimum=min(samples),
                p95=ordered[max(0, math.ceil(.95*len(samples))-1)])


def tensor_digest(tensors):
    digest = hashlib.sha256()
    for value in tensors:
        digest.update(str((tuple(value.shape), str(value.dtype))).encode())
        digest.update(value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


class FixedState:
    """Only snapshot rows/slots the probe can write; CPU ownership is untouched."""
    def __init__(self, joint, source, state_slots, kv_slots):
        graph = joint.graph
        self.graph, self.source = graph, source
        device = source.hidden.device
        self.state_ids = torch.tensor(state_slots, device=device, dtype=torch.long)
        self.kv_ids = torch.tensor(kv_slots, device=device, dtype=torch.long)
        if len(set(kv_slots)) != len(kv_slots):
            raise ValueError('fixed core probe KV destinations alias')
        self.bank = graph.recurrent_hidden_bank.index_select(0, self.state_ids).clone()
        self.tokens = graph.recurrent_token_bank.index_select(0, self.state_ids).clone()
        self.positions = graph.recurrent_position_bank.index_select(0, self.state_ids).clone()
        values, _ = payload_views(source.payload, source.normal + source.tree)
        self.row_ids = values[MetadataRow.REQUEST, :source.normal].unique()
        self.mapping = graph.model_runner.req_to_token_pool.req_to_token
        self.rows = self.mapping.index_select(0, self.row_ids).clone()
        self.ring = graph.decode_slots.allocation_cursor.clone()
        self.tree = source.tree_hidden.clone()
        self.hidden = source.hidden.clone()
        self.cache = source.cache.clone()
        self.payload = source.payload.clone()
        self.ancestors = source.ancestors.clone()
        self.sums = source.sums.clone()
        self.prefix = source.prefix.clone()
        self.cpu_allocator = (graph.decode_slots.next, graph.decode_slots.ring_head,
                              frozenset(graph.decode_slots.live))
        pool = graph.model_runner.token_to_kv_pool
        self.kv = []
        for layer in graph.model_runner.model.attention_layers['recurrent']:
            for buffer in (pool.get_key_buffer(layer.layer_id), pool.get_value_buffer(layer.layer_id)):
                self.kv.append((buffer, buffer.index_select(0, self.kv_ids).clone()))

    def restore(self):
        graph = self.graph
        graph.recurrent_hidden_bank.index_copy_(0, self.state_ids, self.bank)
        graph.recurrent_token_bank.index_copy_(0, self.state_ids, self.tokens)
        graph.recurrent_position_bank.index_copy_(0, self.state_ids, self.positions)
        self.mapping.index_copy_(0, self.row_ids, self.rows)
        graph.decode_slots.allocation_cursor.copy_(self.ring)
        for buffer, saved in self.kv:
            buffer.index_copy_(0, self.kv_ids, saved)
        self.source.tree_hidden.copy_(self.tree)
        self.source.hidden.copy_(self.hidden)
        self.source.cache.copy_(self.cache)
        self.source.payload.copy_(self.payload)
        self.source.ancestors.copy_(self.ancestors)
        self.source.sums.copy_(self.sums)
        self.source.prefix.copy_(self.prefix)
        assert self.cpu_allocator == (graph.decode_slots.next, graph.decode_slots.ring_head,
                                     frozenset(graph.decode_slots.live)), 'probe changed CPU KV ownership'


class OuroCoreProbe:
    def __init__(self, joint, directory):
        if joint.inline_pre or joint.inline_post or joint.pack_metadata or joint.check:
            raise ValueError('fixed core probe requires separate IO, unpacked staging and CHECK=0')
        self.joint = joint
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.repeats = int(os.environ.get('LOOPAHEAD_OURO_CORE_PROBE_REPEATS', '12'))
        if not 3 <= self.repeats <= 100:
            raise ValueError('core probe repeats must be 3..100')
        self.widths = (4, 8, 12, 16)
        self.completed = False
        self.profile = os.environ.get('LOOPAHEAD_OURO_CORE_PROBE_PROFILE', '0') == '1'
        # Capture before prefill, never overwrite live prefix KV during warmup.
        normals = sorted({n for n, _ in joint.shapes})
        for normal in normals:
            for width in self.widths:
                if (normal, width) not in joint.shapes:
                    joint._capture(normal, width)

    def _set_input(self, target, source, pending, saved):
        n, t = target.normal, target.tree
        src, original = payload_views(saved.payload, source.normal + source.tree)
        dst, dst_original = payload_views(target.payload, n+t)
        dst[:, :n].copy_(src[:, :n])
        dst_original[:n].copy_(original[:n])
        plan = width_plan(pending.tree.tokens, pending.tree.depths, pending.tree.ancestor_mask, t)
        for row in range(t):
            dst[:, n+row].copy_(src[:, n])
        dst[MetadataRow.TOKEN, n:].copy_(torch.tensor(plan['tokens'], device=dst.device))
        dst[MetadataRow.POSITION, n:].copy_(torch.tensor(plan['depths'], device=dst.device) + pending.prefix)
        dst[MetadataRow.SEQUENCE_LENGTH, n:].copy_(dst[MetadataRow.POSITION, n:] + 1)
        dst_original[n:].copy_(dst[MetadataRow.SEQUENCE_LENGTH, n:])
        target.ancestors.copy_(torch.tensor(plan['ancestors'], dtype=torch.int32, device=dst.device))
        target.sums.copy_(torch.tensor(plan['sums'], dtype=torch.int32, device=dst.device))
        target.prefix.fill_(pending.prefix)
        target.cache[:n].copy_(saved.kv_ids[:n])
        target.cache[n:].copy_(torch.tensor(pending.reserved[:t], device=dst.device))
        target.tree_hidden[:4].copy_(saved.tree[:4])
        if t > 4:
            target.tree_hidden[4:].copy_(saved.tree[:1].expand(t-4, -1))
        target.hidden[:n].copy_(saved.bank)
        target.hidden[n:].copy_(target.tree_hidden)

    def _profile_graph(self, replay, restore, name):
        restore()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as profiler:
            with torch.profiler.record_function(name):
                replay()
                torch.cuda.synchronize()
        path = self.root / (name + '.trace.json')
        profiler.export_chrome_trace(str(path))
        events = json.loads(path.read_text())['traceEvents']
        grouped = {}
        for event in events:
            if event.get('cat') == 'kernel' and event.get('ph') == 'X':
                item = grouped.setdefault(event['name'], dict(calls=0, total_us=0.))
                item['calls'] += 1
                item['total_us'] += event['dur']
        return dict(trace=str(path), gpu_kernel_total_us=sum(x['total_us'] for x in grouped.values()),
                    gpu_kernel_calls=sum(x['calls'] for x in grouped.values()),
                    kernels=sorted((dict(name=k, **v) for k,v in grouped.items()),
                                   key=lambda x: -x['total_us']))

    @torch.inference_mode()
    def run(self, request, pending, source, state_slots, reserved):
        if self.completed or source.tree < 16 or pending.tree.node_count < 4:
            return
        torch.cuda.synchronize()
        saved = FixedState(self.joint, source, state_slots, [*reserved, *pending.reserved])
        self.probed_pending = pending
        input_digest = tensor_digest([saved.payload, saved.bank, saved.tokens, saved.positions,
                                      saved.tree, saved.hidden, saved.cache, saved.rows,
                                      saved.ring, saved.ancestors, saved.sums, saved.prefix,
                                      *(kv for _, kv in saved.kv)])
        report = dict(diagnostic_only=True, timing_eligible=False,
                      protocol='Restore live state before every replay; restore and an 8M-cycle GPU launch guard are outside timing; four fixed real nodes plus isolated dummy rows; all profiler captures follow all timing samples.',
                      normal_rows=source.normal, logical_tree_nodes=4, source_tree_nodes=pending.tree.node_count,
                      prefix=pending.prefix, ordinary_state_slots=list(state_slots),
                      ordinary_kv_slots=list(reserved), tree_kv_slots=list(pending.reserved),
                      fixed_input_sha256=input_digest,
                      node_tokens=list(pending.tree.tokens[:4]), node_depths=list(pending.tree.depths[:4]),
                      measurements=[], profiles=[])
        reference = None
        profiling_tasks = []
        try:
            for width in self.widths:
                shape = self.joint.shapes[(source.normal, width)]
                def restore(shape=shape):
                    saved.restore()
                    self._set_input(shape, source, pending, saved)
                controls = {}
                expected_outputs = {}
                for mode in ('split', 'joined'):
                    key = ShapeKey(size=shape.normal+width,
                        variant_label=f'joint_q1_{shape.normal}_{width}_{mode}')
                    full = lambda key=key, batch=shape.batch: self.joint.backend.replay(key, batch)
                    restore()
                    full()  # metadata and exact KV indices for model-only capture
                    torch.cuda.synchronize()
                    restore()
                    torch.cuda.synchronize()
                    pure = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(pure):
                        self.joint._forward_model(shape, mode)
                    controls[mode] = (full, pure)
                for repeat_round in range(3):
                    for mode in (('split', 'joined') if repeat_round % 2 == 0 else ('joined', 'split')):
                        for kind in ('full_graph', 'model_and_partition_save'):
                            full, pure = controls[mode]
                            replay = full if kind == 'full_graph' else pure.replay
                            samples, launches, waits, guards = [], [], [], []
                            for index in range(self.repeats + 2):
                                restore()
                                torch.cuda.synchronize()
                                start, done = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                                guard_start = torch.cuda.Event(enable_timing=True)
                                guard_start.record()
                                # Keep START queued until the host has issued
                                # replay; otherwise an idle GPU's event span can
                                # accidentally include driver submission time.
                                torch.cuda._sleep(8_000_000)
                                start.record()
                                issued = time.perf_counter()
                                replay()
                                launches.append((time.perf_counter()-issued)*1000)
                                done.record()
                                consumer = time.perf_counter()
                                done.synchronize()
                                waits.append((time.perf_counter()-consumer)*1000)
                                samples.append(start.elapsed_time(done))
                                guards.append(guard_start.elapsed_time(start))
                                if guards[-1] <= launches[-1]:
                                    raise RuntimeError('GPU timing guard too short to exclude host submission')
                            current = shape.hidden[:shape.normal+4].clone()
                            if not torch.isfinite(current).all():
                                raise RuntimeError('nonfinite hidden in fixed-state core probe')
                            error = None if reference is None else float((current.float()-reference.float()).abs().max())
                            if reference is None:
                                reference = current
                            valid_kv = saved.kv_ids[:shape.normal+4]
                            written_kv = [buffer.index_select(0, valid_kv) for buffer,_ in saved.kv]
                            output_digest = tensor_digest([current, *written_kv])
                            if kind == 'full_graph':
                                expected_outputs[mode] = output_digest
                            elif expected_outputs[mode] != output_digest:
                                raise RuntimeError('model-only hidden/KV differ from full graph at identical width/mode')
                            report['measurements'].append(dict(physical_tree_rows=width, mode=mode,
                                scope=kind, repeat_round=repeat_round,
                                gpu_ms=timing_summary(samples[2:]),
                                enqueue_host_ms=timing_summary(launches[2:]),
                                untimed_launch_guard_ms=timing_summary(guards[2:]),
                                guarded_wait_including_delay_ms=timing_summary(waits[2:]),
                                hidden_max_error_vs_width4_split=error,
                                output_hidden_kv_sha256=output_digest,
                                model_only_matches_full_hidden_kv=True))
                if self.profile and width in (4,16):
                    for mode, (full, _) in controls.items():
                        profiling_tasks.append((full, restore, f'full_w{width}_{mode}'))
            # CUPTI can change subsequent graph submission costs. Do not mix
            # profiled and unprofiled samples in a graph-width comparison.
            for full, restore, name in profiling_tasks:
                report['profiles'].append(self._profile_graph(full, restore, name))
            self.completed = True
        finally:
            saved.restore()
            torch.cuda.synchronize()
            current = FixedState(self.joint, source, state_slots, [*reserved, *pending.reserved])
            report['restored_state_sha256'] = tensor_digest([current.payload, current.bank,
                current.tokens, current.positions, current.tree, current.hidden, current.cache,
                current.rows, current.ring, current.ancestors, current.sums, current.prefix,
                *(kv for _, kv in current.kv)])
            report['live_state_restored_exact'] = report['restored_state_sha256'] == input_digest
            (self.root/'fixed_state.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
            if not report['live_state_restored_exact']:
                raise RuntimeError('fixed-state core diagnostic failed to restore live inputs/KV')

    def record_consumer(self, pending, readiness, wait_ms):
        record = dict(prefix=pending.prefix, actual_nodes=pending.tree.node_count,
                      profiler_enabled=self.profile,
                      producer_span_includes_fixed_probe=pending is getattr(self, 'probed_pending', None),
                      physical_tree_rows=pending.graph_width,
                      joint=bool(getattr(pending, 'joint_normal_width', 0)),
                      normal_rows=getattr(pending, 'joint_normal_width', 0),
                      consumer_wait_ms=wait_ms, **readiness,
                      producer_to_model_done_span_ms=pending.started.elapsed_time(pending.model_done),
                      model_done_to_selection_done_span_ms=pending.model_done.elapsed_time(pending.done))
        # Append only generated diagnostic records; no source/input mutations.
        with (self.root/'consumers.jsonl').open('a') as output:
            output.write(json.dumps(record) + '\n')
