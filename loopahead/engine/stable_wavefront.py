"""Stable Raven ordinary cycles: identical CORE-K and POST in one CUDA graph.

No extra rows, no skipped recurrence, no target verifier or private stream.
The same state-bank boundary and native post batch width are retained. CPU KV
reservations and publication occur in core-then-post order, just as before.
Only an exact, single-use post receipt can consume the precomputed output.
"""
from dataclasses import dataclass
import json
import os
import time

import torch
from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend

from .metadata import payload_views
from .ordinary_causal import causal_cursor_views
from .ordinary_core_k import commit_core_cursors

FLAG = 'LOOPAHEAD_RAVEN_STABLE_WAVEFRONT'


@dataclass(frozen=True)
class PostReceipt:
    rows: tuple
    stages: tuple
    branches: tuple
    parents: tuple
    slots: tuple
    output: object

    def consume(self, rows, stages, branches, parents, slots):
        actual = tuple(rows), tuple(stages), tuple(branches), tuple(parents), tuple(slots)
        expected = self.rows, self.stages, self.branches, self.parents, self.slots
        if actual != expected:
            raise RuntimeError('stable wavefront post receipt does not match the actual consumer')
        return self.output


def stable_rows(start_stages, post_rows, *, stride, endpoints, prepared_rows=()):
    """Existing states or explicit PRE-completed births, exact planned rows."""
    prepared = set(prepared_rows)
    if (not start_stages or any(stage < 0 for stage in start_stages)
            or any(stage == 0 and row not in prepared for row, stage in enumerate(start_stages))):
        return False
    expected = tuple(i for i, stage in enumerate(start_stages)
                     if stage + stride - 1 in endpoints)
    return bool(expected) and tuple(post_rows) == expected


def bind_native_attention_views(attention, batch):
    """Capture-time structural views, not another metadata-update kernel.

    Triton replay refills buffers but retains the last capture's Python views.
    Within a combined graph core and post have DIFFERENT widths. Rebind those
    native views at each boundary, including repeated capture warmups, so a
    narrower post indptr/split view cannot leak into the next core invocation.
    The subsequent native preamble performs exactly the original GPU refill.
    """
    attention.forward_metadata = attention._build_cuda_graph_forward_metadata(
        batch.batch_size, batch.forward_mode, batch.spec_info, None)


def prepare_post(request, stages, branches, parents, slots):
    positions = getattr(request, '_ordinary_causal_positions', None)
    if positions is None:
        cursors = request.branch_manager.get_or_create_cursors('post', stages, branches, parents)
        views = cursors
    else:
        cursors, views = causal_cursor_views(request.branch_manager, 'post', stages,
            branches, parents, [positions[branch] for branch in branches])
    policy = getattr(request, 'q1_final_prefix_policy', None)
    if policy is not None:
        request._q1_final_post_limits = [policy.plan(request._q1_final_lanes[branch],
            stage=stage, input_position=view.seq_len)
            for branch, stage, view in zip(branches, stages, views, strict=True)]
        request._q1_final_post_stages = tuple(stages)
        request.runner.decode_cuda_graph_runner.q1_final_prefix.stage(
            request, ('ordinary', len(branches)), request._q1_final_post_limits)
    batch, reserved = request.batches.decode('post', views, [0] * len(branches), slots)
    batch.recurrent_role = 'post'
    return cursors, batch, reserved


class RavenStableWavefrontGraphs:
    def __init__(self, graph, core):
        self.graph, self.core = graph, core
        self.mode = os.environ.get(FLAG, 'off')
        if self.mode not in ('off', 'graph'):
            raise ValueError('stable wavefront must be off or graph')
        self.enabled = self.mode == 'graph'
        self.check = os.environ.get(FLAG + '_CHECK', '0') == '1'
        if core.probe or graph.model_runner.model.spec.family != 'raven':
            raise ValueError('stable wavefront requires uninstrumented native Raven ordinary CORE-K')
        if graph.attn_backend.sliding_window_size not in (None, -1, 0):
            raise ValueError('stable wavefront currently requires nonwindow native DECODE')
        self.backend = FullCudaGraphBackend(graph)
        self.shapes = {}
        max_width = int(os.environ.get(FLAG + '_MAX_WIDTH', '8'))
        if max_width < 1:
            raise ValueError('stable wavefront max width must be positive')
        # Exact widths only. This deliberately retains separate native GEMM
        # and attention batch shapes rather than padding ordinary/post rows.
        for width in core.shapes:
            if width <= max_width:
                for post_width in graph.role_batch_sizes['post']:
                    if post_width <= width:
                        self._capture(width, post_width)

    def _capture(self, width, post_width):
        from copy import copy
        graph = self.graph
        post_batch = copy(self.core.shapes[width].batches[-1])
        post_batch.batch_size = post_width
        post_batch.input_ids = graph.input_ids[:post_width]
        post_batch.positions = graph.positions[:post_width]
        post_batch.req_pool_indices = graph.req_pool_indices[:post_width]
        post_batch.seq_lens = graph.seq_lens[:post_width]
        post_batch.out_cache_loc = graph.out_cache_loc[:post_width]
        _, post_batch.orig_seq_lens = payload_views(graph.direct_graph_payload('post', post_width), post_width)
        post_batch.seq_lens_cpu = torch.ones(post_width, dtype=torch.int32)
        post_batch.seq_lens_sum = post_width
        post_batch.recurrent_role = 'post'
        key = ShapeKey(size=width, variant_label=f'raven_stable_k{self.core.stride}_post{post_width}')
        with graph_capture() as context:
            with self.backend.capture_session(context.stream):
                with forward_context(ForwardContext(attn_backend=graph.attn_backend)):
                    graph.attn_backend.init_forward_metadata_out_graph(post_batch, in_capture=True)
                    self.backend.capture_one(key, lambda: self._run(width, post_width, post_batch))
        self.shapes[width, post_width] = key, post_batch

    def _run(self, width, post_width, post_batch):
        graph = self.graph
        bind_native_attention_views(graph.attn_backend, self.core.shapes[width].batches[0])
        self.core._run(self.core.shapes[width], width)
        bind_native_attention_views(graph.attn_backend, post_batch)
        graph._capture_staged_metadata(post_width, 'post', post_batch.input_ids, post_batch.positions, post_batch)
        graph._capture_state_inputs(post_width, 'post', post_batch)
        graph._capture_token_position_transfer(post_width, 'post', post_batch.input_ids, post_batch.positions)
        graph._capture_mapping_and_attention_preamble(post_batch)
        output = graph.model_runner.model.forward(post_batch.input_ids, post_batch.positions, post_batch)
        graph._capture_state_scatter(post_width, 'post', output)
        return output

    def supports(self, request, starts, rows, steps, *, prepared_rows=()):
        return (self.enabled and steps == self.core.stride
                and (len(starts), len(rows)) in self.shapes
                and self.core.causal == (getattr(request, '_ordinary_causal_positions', None) is not None)
                and getattr(request, '_joint_q1_pending', None) is None
                and getattr(request, '_joint_q1_post_pending', None) is None
                and getattr(request, '_raven_private_controller', None) is None
                and stable_rows(starts, rows, stride=steps, endpoints=request.endpoint_stages,
                                prepared_rows=prepared_rows))

    def execute(self, request, starts, tokens, branches, parents, slots, rows):
        if getattr(request, '_stable_post_pending', None) is not None:
            raise RuntimeError('stable wavefront attempted to overwrite an unconsumed post result')
        stages = tuple(starts[row] + self.core.stride - 1 for row in rows)
        selected_branches = tuple(branches[row] for row in rows)
        selected_parents = tuple(parents[row] for row in rows)
        selected_slots = tuple(slots[row] for row in rows)
        started = time.perf_counter() if self.check else None
        core = self.core.prepare(request, starts, tokens, branches, parents, slots)
        post_cursors, post_batch, post_reserved = prepare_post(request, stages,
            selected_branches, selected_parents, selected_slots)
        key, _ = self.shapes[len(tokens), len(rows)]
        if self.check and len(getattr(request, '_stable_check_records', ())) < 3:
            setup_ms = (time.perf_counter() - started) * 1000
            output = self._compare(request, core, post_cursors, post_batch,
                                   post_reserved, slots, key, setup_ms)
        else:
            output = self.backend.replay(key, post_batch)
        commit_core_cursors(core.cursors, core.reserved)
        commit_core_cursors([post_cursors], post_reserved)
        request._stable_post_pending = PostReceipt(tuple(rows), stages, selected_branches,
            selected_parents, tuple(slots), output)
        request.stable_wavefront_cycles = getattr(request, 'stable_wavefront_cycles', 0) + 1
        request.stable_wavefront_graph_launches_saved = getattr(request, 'stable_wavefront_graph_launches_saved', 0) + 1
        request.stable_wavefront_core_rows = getattr(request, 'stable_wavefront_core_rows', 0) + len(tokens)
        request.stable_wavefront_post_rows = getattr(request, 'stable_wavefront_post_rows', 0) + len(rows)
        request.stable_wavefront_prepared_birth_rows = getattr(request, 'stable_wavefront_prepared_birth_rows', 0) + sum(stage == 0 for stage in starts)
        return core.shape.batches[-1]

    def _compare(self, request, core, post_cursors, post_batch, post_reserved, slots, key, setup_ms):
        """Replay exact prepared inputs/slots both ways, diagnostics only."""
        graph = self.graph
        stream = getattr(graph, 'q1_tree_stream', None)
        if stream is not None:
            torch.cuda.current_stream(graph.model_runner.device).wait_stream(stream)
        mapping = graph.model_runner.req_to_token_pool.req_to_token
        all_views = [*core.views, post_cursors]
        mapping_rows = sorted({idx for cursors in all_views for c in cursors
                               for idx in (c.req_pool_idx, c.pending_parent_req_pool_idx)
                               if idx is not None and idx >= 0})
        row_ids = torch.tensor(mapping_rows, device=mapping.device)
        state_ids = torch.tensor(slots, device=mapping.device)
        saved_mapping = mapping.index_select(0, row_ids).clone()
        saved_ring = graph.decode_slots.allocation_cursor.clone()
        banks = (graph.recurrent_hidden_bank, graph.recurrent_injected_bank,
                 graph.recurrent_token_bank, graph.recurrent_position_bank)
        saved_banks = [bank.index_select(0, state_ids).clone() for bank in banks]
        pool = graph.model_runner.token_to_kv_pool
        kv = []
        for role, reserved in (('recurrent', core.reserved), ('post', post_reserved)):
            ids = torch.tensor(reserved, device=mapping.device)
            for layer in graph.model_runner.model.attention_layers[role]:
                for buffer in (pool.get_key_buffer(layer.layer_id), pool.get_value_buffer(layer.layer_id)):
                    kv.append((buffer, ids))

        def restore():
            mapping.index_copy_(0, row_ids, saved_mapping)
            graph.decode_slots.allocation_cursor.copy_(saved_ring)
            for bank, saved in zip(banks, saved_banks, strict=True):
                bank.index_copy_(0, state_ids, saved)

        post_key = graph.recurrent_graph_keys['post', len(post_cursors), None]
        start, middle, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        start.record()
        self.core.backend.replay(core.shape.key, core.shape.batches[-1])
        middle.record()
        reference = graph.backend.replay(post_key, post_batch)
        end.record()
        native_logits = reference.next_token_logits.clone()
        native_banks = [bank.index_select(0, state_ids).clone() for bank in banks]
        native_mapping = mapping.index_select(0, row_ids).clone()
        native_ring = graph.decode_slots.allocation_cursor.clone()
        native_kv = [buffer.index_select(0, ids).clone() for buffer, ids in kv]
        end.synchronize()
        native_ms = start.elapsed_time(end)
        core_ms, post_ms = start.elapsed_time(middle), middle.elapsed_time(end)
        restore()
        candidate_start, candidate_end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        candidate_start.record()
        candidate = self.backend.replay(key, post_batch)
        candidate_end.record()
        candidate_end.synchronize()
        candidate_logits = candidate.next_token_logits
        errors = dict(logits=(candidate_logits.float() - native_logits.float()).abs().max().item(),
            kv=max((buffer.index_select(0, ids).float() - expected.float()).abs().max().item()
                   for (buffer, ids), expected in zip(kv, native_kv, strict=True)))
        unchanged = dict(mapping=torch.equal(mapping.index_select(0, row_ids), native_mapping),
            allocation_cursor=torch.equal(graph.decode_slots.allocation_cursor, native_ring),
            argmax=torch.equal(candidate_logits.argmax(-1), native_logits.argmax(-1)),
            **{name: torch.equal(bank.index_select(0, state_ids), expected)
               for name, bank, expected in zip(('hidden', 'injected', 'token', 'position'), banks, native_banks, strict=True)})
        finite = bool(torch.isfinite(candidate_logits).all().item())
        record = dict(width=len(slots), post_width=len(post_cursors), K=self.core.stride,
            setup_host_ms=setup_ms, ordinary_core_gpu_ms=core_ms, ordinary_post_gpu_ms=post_ms,
            ordinary_total_gpu_ms=native_ms, stable_total_gpu_ms=candidate_start.elapsed_time(candidate_end),
            errors=errors, unchanged=unchanged, finite=finite,
            virtual_core_rows=sum(c.pending_parent_req_pool_idx is not None and c.pending_parent_req_pool_idx < 0
                                  for cursors in core.views for c in cursors))
        records = getattr(request, '_stable_check_records', [])
        records.append(record)
        request._stable_check_records = records
        if not finite or any(errors.values()) or not all(unchanged.values()):
            raise RuntimeError('stable wavefront fixed-state mismatch: ' + json.dumps(record))
        return candidate
