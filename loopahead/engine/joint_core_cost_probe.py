"""Diagnostic-only real-width Raven core timing with restored live state.

No candidates, recurrence stages or target computations are removed. Joined
and split controls share identical role metadata and causal attention indices;
split means two MODEL partitions, not the original two-stream tree path.
Independent probe inputs/scratch are captured before any request is prefetched.
Never use the diagnostic request's wall time as a throughput measurement.
"""
from collections import Counter
from contextlib import nullcontext
from copy import copy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend

from .joint_core_k import JointKShape, joint_k_layout
from .metadata import MetadataRow, payload_views
from .ouro_core_probe import tensor_digest, timing_summary
from .raven_private_decode import private_triton_backend
from ..modeling.contracts import RecurrentState
from ..modeling.invariant_gemm import (projection_launch_audit, projection_tile,
                                      projection_tile_override)


def prefix_bucket(prefix):
    if not isinstance(prefix, int) or isinstance(prefix, bool) or prefix < 0:
        raise ValueError('prefix must be a nonnegative integer')
    return 1 << max(0, (max(1, prefix) - 1).bit_length())


def cost_control(kind, mode):
    """CPU-only capture plan; tiles never partition or pad the actual rows."""
    if kind == 'tiles' and mode in ('native', 'm16', 'm32'):
        return 'joined', {'native': None, 'm16': 16, 'm32': 32}[mode]
    if kind == 'grouping' and mode in ('joined', 'split', 'parallel'):
        return ('split' if mode == 'parallel' else mode), None
    raise ValueError('unknown joint cost kind/control')


def tile_launch_summary(audit, rows, tile):
    """Fail closed if the requested tile did not reach every small projection."""
    if not audit or not any(key[0] == 'gemm' for key in audit):
        raise RuntimeError('joint tile probe did not observe real projection launches')
    if any(key[1] != rows or key[-1] != tile or count < 1 for key, count in audit.items()):
        raise RuntimeError('joint projection launches did not use the same rows/requested tile')
    return [dict(family=family, rows=m, input_features=k, output_features=n,
                 tile=bm, launches=count)
            for (family,m,k,n,bm),count in sorted(audit.items())]


def private_cycle(source):
    """Clone all writable graph input/output, metadata and attention scratch."""
    first = source.steps[0]
    n, t = first.normal, first.tree
    meta, footer, stride = joint_k_layout(n, t)
    arena = copy(first)
    for name in ('hidden', 'injected', 'tree_hidden', 'tree_injected', 'ancestors', 'sums'):
        value = getattr(first, name)
        setattr(arena, name, None if value is None else value.clone())
    if getattr(first, 'group_attn', None) is not None:
        raise ValueError('cost probe currently requires ungrouped native DECODE attention')
    arena.attn = private_triton_backend(first.attn, max_rows=n+t)
    payload = torch.zeros_like(source.payload)
    steps = []
    for offset in range(len(source.steps)):
        step = copy(arena)
        chunk = payload[offset*stride:(offset+1)*stride]
        step.payload = chunk[:meta]
        values, original = payload_views(step.payload, n+t)
        values[MetadataRow.SEQUENCE_LENGTH].fill_(1)
        values[MetadataRow.MAPPING_COPY_LENGTH].fill_(-1)
        values[MetadataRow.STATE_INPUT].fill_(-1)
        values[MetadataRow.STATE_OUTPUT].fill_(-1)
        original.fill_(1)
        extra = chunk[footer:].view(torch.int64)
        step.cache, step.prefix = extra[:n+t], extra[n+t:]
        step.batch = copy(first.batch)
        for field, row in (('input_ids', MetadataRow.TOKEN), ('positions', MetadataRow.POSITION),
                           ('req_pool_indices', MetadataRow.REQUEST), ('seq_lens', MetadataRow.SEQUENCE_LENGTH)):
            setattr(step.batch, field, values[row])
        step.batch.orig_seq_lens, step.batch.out_cache_loc = original, step.cache
        steps.append(step)
    return JointKShape(payload, stride, tuple(steps), None)


class FixedKState:
    """Restore EVERY live destination a K replay may write; no CPU allocation."""
    def __init__(self, graph, source, state_slots, reserved, records):
        self.graph, self.source = graph, source
        first = source.steps[0]
        self.n, self.t, self.K = first.normal, first.tree, len(source.steps)
        all_slots = [*reserved, *(slot for record in records for slot in record[-1])]
        if (len(state_slots) != self.n or len(set(state_slots)) != self.n
                or len(reserved) != self.n*self.K or len(records) != self.K
                or any(len(record[-1]) != self.t for record in records)
                or len(set(all_slots)) != len(all_slots)):
            raise ValueError('fixed K state requires distinct complete ordinary/tree roles')
        device = first.hidden.device
        self.state_ids = torch.tensor(state_slots, device=device, dtype=torch.long)
        self.kv_ids = torch.tensor(all_slots, device=device, dtype=torch.long)
        self.first_kv_ids = torch.tensor([*reserved[:self.n], *records[0][-1]],
                                        device=device, dtype=torch.long)
        self.reserved = tuple(reserved)
        self.row_ids = torch.cat([payload_views(step.payload, self.n+self.t)[0][MetadataRow.REQUEST]
                                  for step in source.steps]).unique()
        if bool((self.row_ids < 0).any()):
            raise ValueError('fixed K probe destination mappings cannot be virtual rows')
        self.mapping = graph.model_runner.req_to_token_pool.req_to_token
        self.rows = self.mapping.index_select(0, self.row_ids).clone()
        self.ring = graph.decode_slots.allocation_cursor.clone()
        self.bank = graph.recurrent_hidden_bank.index_select(0, self.state_ids).clone()
        self.tokens = graph.recurrent_token_bank.index_select(0, self.state_ids).clone()
        self.positions = graph.recurrent_position_bank.index_select(0, self.state_ids).clone()
        injected_bank = graph.recurrent_injected_bank
        self.bank_injected = None if injected_bank is None else injected_bank.index_select(0, self.state_ids).clone()
        self.inputs = {'payload': source.payload.clone()}
        for name in ('hidden', 'injected', 'tree_hidden', 'tree_injected', 'ancestors', 'sums'):
            value = getattr(first, name)
            self.inputs[name] = None if value is None else value.clone()
        self.cpu_allocator = self.ownership()
        pool = graph.model_runner.token_to_kv_pool
        self.kv = [(buffer, buffer.index_select(0, self.kv_ids).clone())
                   for layer in graph.model_runner.model.attention_layers['recurrent']
                   for buffer in (pool.get_key_buffer(layer.layer_id), pool.get_value_buffer(layer.layer_id))]

    def ownership(self):
        slots = self.graph.decode_slots
        return slots.next, slots.ring_head, frozenset(slots.live), tuple(sorted(getattr(slots, 'shared_refs', {}).items()))

    def restore(self):
        graph = self.graph
        self.mapping.index_copy_(0, self.row_ids, self.rows)
        graph.decode_slots.allocation_cursor.copy_(self.ring)
        for bank, value in ((graph.recurrent_hidden_bank, self.bank),
                            (graph.recurrent_token_bank, self.tokens),
                            (graph.recurrent_position_bank, self.positions),
                            (graph.recurrent_injected_bank, self.bank_injected)):
            if bank is not None:
                bank.index_copy_(0, self.state_ids, value)
        for buffer, value in self.kv:
            buffer.index_copy_(0, self.kv_ids, value)
        # Probe buffers are independent, so production graph inputs must never
        # need an overwrite to hide a restoration bug.
        if self.ownership() != self.cpu_allocator:
            raise RuntimeError('fixed K probe changed CPU KV ownership')

    def prepare(self, target, *, model_only=False):
        self.restore()
        target.payload.copy_(self.inputs['payload'])
        first = target.steps[0]
        for name in ('hidden', 'injected', 'tree_hidden', 'tree_injected', 'ancestors', 'sums'):
            value = self.inputs[name]
            if value is not None:
                getattr(first, name).copy_(value)
        if model_only:
            # A full single-step replay has already prepared native attention
            # indices. Keep that scratch, but restore hidden/KV before timing.
            first.hidden[:self.n].copy_(self.bank)
            first.hidden[self.n:].copy_(self.inputs['tree_hidden'])
            first.cache[:self.n].copy_(self.kv_ids[:self.n])
            if first.injected is not None:
                first.injected[:self.n].copy_(self.bank_injected)
                first.injected[self.n:].copy_(self.inputs['tree_injected'])

    def live_digest(self):
        graph = self.graph
        values = [self.mapping.index_select(0, self.row_ids), graph.decode_slots.allocation_cursor,
                  graph.recurrent_hidden_bank.index_select(0, self.state_ids),
                  graph.recurrent_token_bank.index_select(0, self.state_ids),
                  graph.recurrent_position_bank.index_select(0, self.state_ids), self.source.payload]
        if graph.recurrent_injected_bank is not None:
            values.append(graph.recurrent_injected_bank.index_select(0, self.state_ids))
        values += [getattr(self.source.steps[0], name) for name in self.inputs
                   if name != 'payload' and self.inputs[name] is not None]
        values += [buffer.index_select(0, self.kv_ids) for buffer, _ in self.kv]
        return tensor_digest(values)

    def output(self, target, *, full_K):
        ids = self.kv_ids if full_K else self.first_kv_ids
        hidden = target.steps[0].hidden.clone()
        kv = [buffer.index_select(0, ids).clone() for buffer, _ in self.kv]
        if not all(bool(value.isfinite().all()) for value in (hidden, *kv)):
            raise RuntimeError('nonfinite hidden/KV in fixed K cost probe')
        return hidden, kv, tensor_digest([hidden, *kv])


class RavenJointCostProbe:
    def __init__(self, cycle, directory):
        if cycle.check or cycle.joint.check or cycle.joint.mode != 'joined':
            raise ValueError('cost probe requires joined production graphs and other CHECK=0')
        self.cycle, self.graph = cycle, cycle.graph
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.repeats = int(os.environ.get('LOOPAHEAD_RAVEN_JOINT_COST_REPEATS', '8'))
        self.limit = int(os.environ.get('LOOPAHEAD_RAVEN_JOINT_COST_LIMIT', '32'))
        if not 3 <= self.repeats <= 40 or not 1 <= self.limit <= 128:
            raise ValueError('cost probe repeats must be 3..40 and limit 1..128')
        self.backend = FullCudaGraphBackend(self.graph)
        self.kind = os.environ.get('LOOPAHEAD_RAVEN_JOINT_COST_KIND', 'grouping')
        if self.kind not in ('grouping', 'tiles'):
            raise ValueError('joint cost kind must be grouping/tiles')
        self.modes = ('native', 'm16', 'm32') if self.kind == 'tiles' else ('joined', 'split', 'parallel')
        self.model_streams = None if self.kind == 'tiles' else (
            torch.cuda.Stream(device=self.graph.input_ids.device),
            torch.cuda.Stream(device=self.graph.input_ids.device))
        self.capture_audits = {}
        self.shapes, self.keys, self.reports, self.observations = {}, {}, [], Counter()
        model_path = Path(self.graph.model_runner.server_args.model_path).resolve()
        config = model_path/'config.json'
        props = torch.cuda.get_device_properties(self.graph.input_ids.device)
        self.identity = dict(model=str(model_path), model_config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
            K=cycle.stride, gpu=props.name, capability=list(torch.cuda.get_device_capability(self.graph.input_ids.device)),
            numeric_env={key: value for key, value in os.environ.items()
                         if key.startswith(('LOOPAHEAD_RAVEN_', 'LOOPAHEAD_OLMO_', 'LOOPAHEAD_CAUSAL_GROUP_'))
                         and not key.startswith('LOOPAHEAD_RAVEN_JOINT_COST_')})
        # All captures happen at startup, never overwrite a request's live KV.
        for key, source in cycle.shapes.items():
            target = private_cycle(source)
            self.shapes[key] = target
            first = target.steps[0]
            for mode in self.modes:
                for scope in ('K_full', 'step_full', 'step_model'):
                    graph_key = ShapeKey(size=sum(key), variant_label=f'joint_cost_{key[0]}_{key[1]}_{mode}_{scope}')
                    forward = self.parallel_model if mode == 'parallel' else None
                    model_mode, forced_tile = cost_control(self.kind, mode)
                    if scope == 'K_full':
                        replay = lambda target=target, mode=model_mode, forward=forward: cycle._run(
                            target, mode=mode, model_forward=forward)
                    elif scope == 'step_full':
                        replay = lambda first=first, mode=model_mode, forward=forward: cycle.joint._run(
                            first, mode, model_forward=forward)
                    else:
                        replay = (lambda first=first: self.parallel_model(first, 'split')) if forward else (
                            lambda first=first, mode=model_mode: cycle.joint._forward_model(first, mode))
                    override = nullcontext() if forced_tile is None else projection_tile_override(forced_tile)
                    audit_context = projection_launch_audit() if self.kind == 'tiles' else nullcontext()
                    with override, audit_context as audit, graph_capture() as context:
                        with self.backend.capture_session(context.stream):
                            first.attn.init_forward_metadata_out_graph(first.batch, in_capture=True)
                            self.backend.capture_one(graph_key, replay)
                        if self.kind == 'tiles':
                            expected_tile = projection_tile(sum(key), os.environ.get('LOOPAHEAD_RAVEN_SMALL_GEMM_TILE', '16'))
                            self.capture_audits[key, scope, mode] = tile_launch_summary(audit, sum(key), expected_tile)
                    self.keys[key, scope, mode] = graph_key

    def parallel_model(self, shape, _mode):
        """Diagnostic fork/join: disjoint model/attention row slices per role.

        Native causal packing remains on the parent stream. Ordinary queries
        stay together; only the independent tree partition forks. Both finish
        before any next-role scratch/index update or final state scatter.
        """
        attn, batch, n, t = shape.attn, shape.batch, shape.normal, shape.tree
        metadata = attn.forward_metadata
        parent = torch.cuda.current_stream(shape.hidden.device)
        for stream in self.model_streams:
            stream.wait_stream(parent)
        try:
            for stream, (begin,end) in zip(self.model_streams,((0,n),(n,n+t)),strict=True):
                with torch.cuda.stream(stream), forward_context(ForwardContext(attn_backend=attn)):
                    part = copy(batch)
                    part.batch_size = end-begin
                    for field in ('input_ids','positions','req_pool_indices','seq_lens','orig_seq_lens','out_cache_loc'):
                        setattr(part,field,getattr(batch,field)[begin:end])
                    attn.forward_metadata = replace(metadata,kv_indptr=metadata.kv_indptr[begin:end+1],
                        attn_logits=metadata.attn_logits[begin:end],attn_lse=metadata.attn_lse[begin:end],
                        num_kv_splits=metadata.num_kv_splits[begin:end])
                    state = self.graph.model_runner.model.recurrent_executor(RecurrentState(
                        shape.hidden[begin:end],part.positions,
                        None if shape.injected is None else shape.injected[begin:end]),part)
                    shape.hidden[begin:end].copy_(state.hidden)
            for stream in self.model_streams:
                parent.wait_stream(stream)
        finally:
            attn.forward_metadata = metadata
        return RecurrentState(shape.hidden,batch.positions,shape.injected)

    def flush(self):
        protocol = ('Only the projection M tile changes (native policy / forced M16 / forced M32). '
                    'All controls retain joined physical rows without padding, the same K iterations, '
                    'weights, attention, role metadata, hidden/KV and staging. Actual projection launches '
                    'are audited at capture; override is absent during production and replay.' if self.kind == 'tiles' else
                    'Split controls partition model rows but retain identical native causal attention metadata. '
                    'Parallel forks MODEL partitions after common packing and joins each role; '
                    'NOT the original independently staged tree path.')
        report = dict(diagnostic_only=True, timing_eligible=False, identity=self.identity,modes=list(self.modes),
            kind=self.kind,
            protocol='Actual K roles and physical tree width; restore all live state before EVERY replay. '
                     'Restore and GPU enqueue guard are outside event timing. '+protocol,
            observations=[dict(normal=n, tree=t, prefix_upper=p, calls=count)
                          for (n,t,p), count in sorted(self.observations.items())], cases=self.reports)
        (self.root/'fixed_cost.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))

    @torch.inference_mode()
    def run(self, request, pending, source, state_slots, reserved, records, start_stages):
        n, t = source.steps[0].normal, source.steps[0].tree
        signature = n, t, prefix_bucket(pending.prefix)
        self.observations[signature] += 1
        if len(self.reports) >= self.limit or any(tuple(row['signature']) == signature for row in self.reports):
            return
        torch.cuda.synchronize()
        saved = FixedKState(self.graph, source, state_slots, reserved, records)
        input_digest = saved.live_digest()
        target = self.shapes[n,t]
        case = dict(signature=list(signature), normal=n, tree=t, physical_rows=n+t,
                    actual_tree_nodes=pending.tree.node_count, prefix=pending.prefix,
                    start_stages=list(start_stages), K=len(source.steps),
                    prompt_sha256=hashlib.sha256(json.dumps(request.prompt_ids).encode()).hexdigest(),
                    input_sha256=input_digest, measurements=[])
        if self.kind == 'tiles':
            case['projection_launch_audit'] = {scope: {mode: self.capture_audits[(n,t),scope,mode]
                for mode in self.modes} for scope in ('K_full', 'step_full', 'step_model')}
        reference = {}
        try:
            # Alternate modes by round; never compare first-use vs warm-use.
            for round_id in range(3):
                for scope in ('K_full', 'step_full', 'step_model'):
                    for mode in (*self.modes[round_id:], *self.modes[:round_id]):
                        key = self.keys[(n,t),scope,mode]
                        replay = lambda key=key: self.backend.replay(key, target.steps[-1].batch)
                        samples, enqueues, guards = [], [], []
                        for _ in range(self.repeats+2):
                            saved.prepare(target)
                            if scope == 'step_model':
                                self.backend.replay(self.keys[(n,t),'step_full',mode], target.steps[0].batch)
                                saved.prepare(target, model_only=True)
                            torch.cuda.synchronize()
                            start, done, guard = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                            guard.record()
                            torch.cuda._sleep(8_000_000)
                            start.record()
                            issued = time.perf_counter()
                            replay()
                            enqueue = (time.perf_counter()-issued)*1000
                            done.record()
                            done.synchronize()
                            duration, delay = start.elapsed_time(done), guard.elapsed_time(start)
                            if delay <= enqueue:
                                raise RuntimeError('GPU enqueue guard too short to exclude host submission')
                            samples.append(duration)
                            enqueues.append(enqueue)
                            guards.append(delay)
                        hidden, kv, output_digest = saved.output(target, full_K=scope=='K_full')
                        equivalent_scope = 'K_full' if scope=='K_full' else 'step'
                        baseline = reference.setdefault((equivalent_scope, mode), (hidden,kv,output_digest))
                        if output_digest != baseline[2]:
                            raise RuntimeError('identical-scope hidden/KV changed across repeat/model-only controls')
                        other = reference.get((equivalent_scope, self.modes[0]))
                        if mode == self.modes[0]:
                            other = next((reference[equivalent_scope, candidate] for candidate in self.modes[1:]
                                          if (equivalent_scope, candidate) in reference), None)
                        hidden_error = None if other is None else float((hidden.float()-other[0].float()).abs().max())
                        kv_error = None if other is None else max(float((a.float()-b.float()).abs().max())
                            for a,b in zip(kv,other[1],strict=True))
                        case['measurements'].append(dict(scope=scope, mode=mode, repeat_round=round_id,
                            gpu_ms=timing_summary(samples[2:]), enqueue_host_ms=timing_summary(enqueues[2:]),
                            untimed_guard_ms=timing_summary(guards[2:]), hidden_max_error=hidden_error,
                            kv_max_error=kv_error, output_hidden_kv_sha256=output_digest))
        finally:
            saved.restore()
            torch.cuda.synchronize()
            case['restored_sha256'] = saved.live_digest()
            case['live_state_restored_exact'] = case['restored_sha256'] == input_digest
            self.reports.append(case)
            self.flush()
            if not case['live_state_restored_exact']:
                raise RuntimeError('fixed K cost probe did not restore live hidden/KV/input/mapping')
