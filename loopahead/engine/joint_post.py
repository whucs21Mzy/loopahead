"""Join ordinary endpoint readouts and a ready Raven q1 tree readout.

The ordinary and tree rows share the trained POST model, not their timelines.
Ordinary rows retain their endpoint-specific causal mappings; every tree row
reads only its q1 role's prefix and ancestors. Core hidden/injection banks are
read-only here, so a POST readout cannot alter later recurrent computation.
"""

from copy import copy
from dataclasses import dataclass
import math
import os
from types import SimpleNamespace

import torch
import triton
from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode, CaptureHiddenMode
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from ..modeling.contracts import RecurrentState
from .graph_ops import allocate_decode_slots, copy_state_rows, update_causal_request_mapping
from .joint_core import _fill_tree_indices, validate_joint_rows
from .metadata import DecodeStagingSlot, MetadataRow, payload_size, payload_views
from .raven_private_decode import private_triton_backend


@dataclass
class JointPostShape:
    normal: int
    tree: int
    payload: object
    cache: object
    hidden: object
    tree_hidden: object
    ancestors: object
    sums: object
    prefix: object
    batch: object
    attn: object
    key: object
    q1_final_prefix_limits: object = None


def validate_joint_post(request, pending, cursors, views, slots):
    """Validate role/state identity before reserving any ordinary KV slots."""
    if len(views) != len(cursors):
        raise ValueError('joint post requires one upload view per ordinary row')
    if pending.joint_core_steps != request.endpoint_stages[0] + 1:
        raise RuntimeError('joint post requires every q1 core iteration')
    role, stage, cursor, prefix, reserved = pending.raven_parallel_roles[-1]
    if role != 'post' or stage != request.endpoint_stages[0]:
        raise RuntimeError('joint post tree endpoint mismatch')
    if len(reserved) != pending.graph_width:
        raise ValueError('joint post tree reservation width mismatch')
    if cursor.seq_len != prefix:
        raise ValueError('joint post tree cursor no longer matches its reserved prefix')
    validate_joint_rows(cursors, cursor, prefix, slots)
    if any(view.req_pool_idx != ordinary.req_pool_idx
           for ordinary, view in zip(cursors, views, strict=True)):
        raise ValueError('joint post upload view changed ordinary destination')
    return cursor, prefix, reserved


def _finite_max(errors, label):
    """Do not let Python max silently discard a later NaN comparison."""
    values = tuple(errors)
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError(f'joint post non-finite {label} diagnostic: {values}')
    return max(values, default=0.)


class RavenJointPostGraphs:
    """Exact-width POST graphs with private inputs, output and attention scratch.

    Instantiate only when POST or POST_CAPTURE is requested. Capture-only arms
    receive the same shapes/arena without using the fused runtime path.
    """

    def __init__(self, graph):
        if (graph.model_runner.model.spec.family != 'raven'
                or graph.model_runner.tp_group.world_size != 1
                or not graph.tree_decode_attention
                or graph.model_runner.server_args.page_size != 1):
            raise ValueError('joint post requires Raven TP1/page1/per-node DECODE')
        if graph.attn_backend.sliding_window_size not in (None, -1, 0):
            raise ValueError('joint post does not support sliding-window attention')
        if getattr(getattr(graph, 'raven_joint_core', None), 'mode', None) != 'joined':
            raise ValueError('joint post requires joined q1 core graphs')
        self.graph = graph
        flag = os.environ.get('LOOPAHEAD_RAVEN_JOINT_Q1_POST', '0')
        if flag not in ('0', '1'):
            raise ValueError('joint post must be 0 or 1')
        self.enabled = flag == '1'
        self.check = os.environ.get('LOOPAHEAD_RAVEN_JOINT_Q1_POST_CHECK', '0') == '1'
        self.prefix_check = os.environ.get('LOOPAHEAD_RAVEN_Q1_FINAL_PREFIX_CHECK', '0') == '1'
        if self.prefix_check and not graph.q1_final_prefix.captured:
            raise ValueError('q1 prefix fixed-state check requires captured controls')
        maximum = int(os.environ.get('LOOPAHEAD_RAVEN_JOINT_Q1_POST_MAX_NORMAL', '8'))
        if not 1 <= maximum <= 48:
            raise ValueError('joint post normal width must be in 1..48')
        self.backend = FullCudaGraphBackend(graph)
        self.shapes = {}
        for normal in graph.role_batch_sizes['post']:
            for tree in graph.q1_tree_graph_widths:
                if normal <= maximum and normal + tree <= 64:
                    self._capture(normal, tree)

    def supports(self, normal, tree):
        return self.enabled and (normal, tree) in self.shapes

    def _capture(self, normal, tree):
        graph, device = self.graph, self.graph.input_ids.device
        width = normal + tree
        payload = torch.zeros(payload_size(width), dtype=torch.uint8, device=device)
        values, original = payload_views(payload, width)
        values[MetadataRow.SEQUENCE_LENGTH].fill_(1)
        values[MetadataRow.MAPPING_COPY_LENGTH].fill_(-1)
        values[MetadataRow.STATE_INPUT].fill_(-1)
        values[MetadataRow.STATE_OUTPUT].fill_(-1)
        original.fill_(1)
        hidden = torch.zeros((width, graph.recurrent_hidden_bank.shape[1]),
                             dtype=graph.recurrent_hidden_bank.dtype, device=device)
        cache = torch.zeros(width, dtype=torch.int64, device=device)
        batch = ForwardBatch(forward_mode=ForwardMode.DECODE, batch_size=width,
            input_ids=values[MetadataRow.TOKEN], positions=values[MetadataRow.POSITION],
            req_pool_indices=values[MetadataRow.REQUEST], seq_lens=values[MetadataRow.SEQUENCE_LENGTH],
            orig_seq_lens=original, seq_lens_cpu=torch.ones(width, dtype=torch.int32),
            out_cache_loc=cache, seq_lens_sum=width, spec_algorithm=SpeculativeAlgorithm.NONE,
            capture_hidden_mode=CaptureHiddenMode.NULL)
        batch.recurrent_role = 'post'
        batch.loopahead_all_logits = True
        attn = private_triton_backend(graph.attn_backend, max_rows=width)
        key = ShapeKey(size=width, variant_label=f'joint_q1_post_{normal}_{tree}')
        shape = JointPostShape(normal, tree, payload, cache, hidden,
            torch.zeros_like(hidden[:tree]),
            torch.zeros((tree, tree), dtype=torch.int32, device=device),
            torch.arange(tree + 1, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device), batch, attn, key)
        arena = getattr(graph, 'q1_final_prefix', None)
        if arena is not None and arena.captured:
            shape.q1_final_prefix_limits = arena.control(('joint_post', normal, tree), width)
        with graph_capture() as context:
            with self.backend.capture_session(context.stream):
                attn.init_forward_metadata_out_graph(batch, in_capture=True)
                self.backend.capture_one(key, lambda: self._run(shape))
        self.shapes[(normal, tree)] = shape

    def _run(self, shape):
        graph, n, t = self.graph, shape.normal, shape.tree
        batch, attn = shape.batch, shape.attn
        values, _ = payload_views(shape.payload, n + t)
        slots = values[MetadataRow.STATE_INPUT]
        copy_state_rows(graph.recurrent_hidden_bank, shape.hidden, slots, gather=True)
        shape.hidden[n:].copy_(shape.tree_hidden)
        # Ordinary POST restores the actual token/position written by core,
        # rather than using the dummy token IDs passed by request.post.
        copy_state_rows(graph.recurrent_token_bank, batch.input_ids[:n], slots[:n], gather=True)
        copy_state_rows(graph.recurrent_position_bank, batch.positions[:n], slots[:n], gather=True)
        allocate_decode_slots(graph.decode_slots.free_slots, graph.decode_slots.allocation_cursor,
                              values[MetadataRow.MAPPING_COPY_LENGTH, :n], shape.cache[:n])
        update_causal_request_mapping(graph.model_runner.req_to_token_pool.req_to_token,
            values[MetadataRow.REQUEST, :n], values[MetadataRow.PARENT_REQUEST, :n],
            values[MetadataRow.MAPPING_COPY_LENGTH, :n], batch.positions[:n], shape.cache[:n])
        attn.init_forward_metadata_out_graph(batch)
        _fill_tree_indices[(t,)](attn.req_to_token, batch.req_pool_indices[n:], shape.prefix,
            shape.cache[n:], shape.ancestors, shape.sums, attn.kv_indptr, attn.cuda_graph_kv_indices,
            n, t, attn.req_to_token.stride(0), triton.next_power_of_2(t))
        if getattr(shape, 'q1_final_prefix_limits', None) is not None:
            graph.q1_final_prefix.apply(attn, shape.q1_final_prefix_limits)
        with forward_context(ForwardContext(attn_backend=attn)):
            state = RecurrentState(shape.hidden, batch.positions)
            return graph.model_runner.model.post_executor(state, batch.input_ids, batch).next_token_logits

    def execute(self, request, pending, cursors, views, state_slots):
        """Replay on the caller's ordinary stream and return ordinary/tree logits.

        Logit tensors are graph-owned views; consume them before another joint
        POST replay (the graph pool can alias outputs across shapes). The caller
        publishes pending.q1_logits/model_done only after
        this returns. Tree cursor/state ownership remains pending's, unchanged.
        """
        graph, n, t = self.graph, len(cursors), pending.graph_width
        if not self.supports(n, t):
            raise ValueError('joint post shape is not enabled/captured')
        tree_cursor, prefix, tree_reserved = validate_joint_post(
            request, pending, cursors, views, state_slots)
        shape = self.shapes[(n, t)]
        depths = (*pending.tree.depths, *((0,) * (t - pending.tree.node_count)))
        tree_views = [SimpleNamespace(req_pool_idx=tree_cursor.req_pool_idx,
            seq_len=prefix + depth, pending_parent_req_pool_idx=None) for depth in depths]
        staging = request.batches._acquire(('joint_post', n, t), lambda: DecodeStagingSlot(n + t))
        staging.stage([*views, *tree_views], [*([0] * n), *pending.joint_ids], shape.payload,
                      [*state_slots, *([-1] * t)])
        reserved = graph.decode_slots.allocate(n)
        shape.tree_hidden.copy_(pending.hidden)
        shape.ancestors.copy_(pending.joint_ancestors)
        shape.sums.copy_(pending.joint_sums)
        shape.prefix.fill_(prefix)
        shape.cache[n:].copy_(pending.joint_metadata[-1][2])
        arena = getattr(graph, 'q1_final_prefix', None)
        if arena is not None and arena.captured:
            normal_limits = request._q1_final_post_limits
            tree_limit = getattr(pending, 'q1_final_prefix_limit', 0)
            limits = [*normal_limits, *([tree_limit] * pending.tree.node_count),
                      *([0] * (t - pending.tree.node_count))]
            arena.stage(request, ('joint_post', n, t), limits)
        checked_shapes = getattr(request, '_joint_post_checked_shapes', set())
        prefix_records = getattr(request, '_q1_final_prefix_checks', [])
        if (getattr(self, 'prefix_check', False) and len(prefix_records) < 3
                and any(limits)):
            logits = self._compare_prefix(request, pending, shape, views, state_slots, reserved, tree_reserved)
        elif self.check and (n, t) not in checked_shapes:
            logits = self._compare(request, pending, shape, views, state_slots, reserved, tree_reserved)
            checked_shapes.add((n, t))
            request._joint_post_checked_shapes = checked_shapes
        else:
            logits = self.backend.replay(shape.key, shape.batch)
        for cursor, slot in zip(cursors, reserved, strict=True):
            cursor.owned_kv_slots.append(slot)
            cursor.seq_len += 1
            cursor.pending_parent_req_pool_idx = None
        return LogitsProcessorOutput(next_token_logits=logits[:n]), logits[n:]

    def _compare_prefix(self, request, pending, shape, views, state_slots, reserved, tree_reserved):
        """Diagnostic only: toggle bounds on identical inputs, mapping and slots.

        Both replays use the *same graph*, so shape/kernel/precision cannot be
        the explanation. Restore allocator/mapping before the treated replay.
        The tested q1 computation can change; q2/final outputs and KV must not.
        """
        graph, n, device = self.graph, shape.normal, shape.hidden.device
        row_ids = torch.tensor([v.req_pool_idx for v in views], device=device)
        state_ids = torch.tensor(state_slots, device=device)
        mapping = graph.model_runner.req_to_token_pool.req_to_token
        before_mapping = mapping.index_select(0, row_ids).clone()
        before_ring = graph.decode_slots.allocation_cursor.clone()
        before_hidden = graph.recurrent_hidden_bank.index_select(0, state_ids).clone()
        before_injected = graph.recurrent_injected_bank.index_select(0, state_ids).clone()
        before_tree = pending.hidden.clone()
        before_final = graph.q1_final_prefix.final_slots.clone()
        limits = shape.q1_final_prefix_limits.clone()
        shape.q1_final_prefix_limits.zero_()
        reference = self.backend.replay(shape.key, shape.batch).clone()
        reference_mapping = mapping.index_select(0, row_ids).clone()
        reference_slots = shape.cache.clone()
        other_rows = [row for row, stage in enumerate(request._q1_final_post_stages)
                      if stage != request.endpoint_stages[0]]
        other_ids = torch.tensor(other_rows, dtype=torch.long, device=device)
        physical = torch.tensor([reserved[row] for row in other_rows], dtype=torch.long, device=device)
        pool = graph.model_runner.token_to_kv_pool
        layers = graph.model_runner.model.attention_layers['post']
        other_kv = [(pool.get_key_buffer(layer.layer_id).index_select(0, physical).clone(),
                     pool.get_value_buffer(layer.layer_id).index_select(0, physical).clone())
                    for layer in layers]
        mapping.index_copy_(0, row_ids, before_mapping)
        graph.decode_slots.allocation_cursor.copy_(before_ring)
        shape.q1_final_prefix_limits.copy_(limits)
        logits = self.backend.replay(shape.key, shape.batch)
        # Synchronous evidence is deliberately separated from timing arms.
        unchanged = dict(
            mapping=torch.equal(mapping.index_select(0, row_ids), reference_mapping),
            write_slots=torch.equal(shape.cache, reference_slots),
            final_slot_map=torch.equal(graph.q1_final_prefix.final_slots, before_final),
            core_hidden=torch.equal(graph.recurrent_hidden_bank.index_select(0, state_ids), before_hidden),
            core_injected=torch.equal(graph.recurrent_injected_bank.index_select(0, state_ids), before_injected),
            tree_hidden=torch.equal(pending.hidden, before_tree),
            other_logits=torch.equal(logits.index_select(0, other_ids), reference.index_select(0, other_ids)),
            other_kv=all(torch.equal(pool.get_key_buffer(layer.layer_id).index_select(0, physical), kv[0])
                and torch.equal(pool.get_value_buffer(layer.layer_id).index_select(0, physical), kv[1])
                for layer, kv in zip(layers, other_kv, strict=True)),
        )
        q1_rows = [row for row, stage in enumerate(request._q1_final_post_stages)
                   if stage == request.endpoint_stages[0]] + list(range(n, n + pending.tree.node_count))
        q1_ids = torch.tensor(q1_rows, dtype=torch.long, device=device)
        actual, expected = logits.index_select(0, q1_ids), reference.index_select(0, q1_ids)
        error = float((actual.float() - expected.float()).abs().max())
        record = dict(normal=n, tree=shape.tree, checked_other_rows=len(other_rows),
            q1_rows=len(q1_rows), q1_logit_max_abs=error,
            q1_top1_changed=int((actual.argmax(-1) != expected.argmax(-1)).sum()),
            unchanged=unchanged, finite=math.isfinite(error))
        records = getattr(request, '_q1_final_prefix_checks', [])
        records.append(record)
        request._q1_final_prefix_checks = records
        if not all(unchanged.values()) or not record['finite']:
            raise RuntimeError(f'q1 FINAL-prefix fixed-state isolation failed: {record}')
        return logits

    def _compare(self, request, pending, shape, views, state_slots, reserved, tree_reserved):
        """Compare against original ordinary/tree POST graphs on identical KV.

        This intentionally synchronizing diagnostic is opt-in and excluded
        from timing. CPU ownership is advanced just once by execute. Snapshot
        and restore the GPU allocator/mapping so both paths write the same slots.
        """
        graph, n = self.graph, shape.normal
        device = shape.hidden.device
        kv_ids = torch.tensor([*reserved, *tree_reserved], device=device)
        if len(set((*reserved, *tree_reserved))) != kv_ids.numel():
            raise RuntimeError('joint post physical KV slots alias')
        row_ids = torch.tensor([view.req_pool_idx for view in views], device=device)
        mapping = graph.model_runner.req_to_token_pool.req_to_token
        saved_mapping = mapping.index_select(0, row_ids).clone()
        saved_ring = graph.decode_slots.allocation_cursor.clone()
        state_ids = torch.tensor(state_slots, device=device)
        saved_hidden = graph.recurrent_hidden_bank.index_select(0, state_ids).clone()
        saved_tree = pending.hidden.clone()
        saved_injected = pending.reference_injected.clone()
        staging = request.batches._acquire(('joint_post_reference', n), lambda: DecodeStagingSlot(n))
        staging.stage(views, [0] * n, graph.direct_graph_payload('post', n), state_slots)
        reference_batch = copy(shape.batch)
        reference_batch.batch_size = n
        reference_batch.loopahead_all_logits = False
        for field in ('input_ids', 'positions', 'req_pool_indices', 'seq_lens',
                      'orig_seq_lens', 'out_cache_loc', 'seq_lens_cpu'):
            setattr(reference_batch, field, getattr(shape.batch, field)[:n])
        expected_normal = graph.execute_exact(reference_batch).next_token_logits.clone()
        role, stage, cursor, prefix, _ = pending.raven_parallel_roles[-1]
        positions, mask, cache_locs = pending.joint_metadata[-1]
        expected_tree = graph.execute_raven_q1_role(role, stage, shape.tree,
            pending.keepalive[0], positions, mask, cursor.req_pool_idx, prefix,
            cache_locs, pending.hidden, pending.reference_injected).clone()
        pool = graph.model_runner.token_to_kv_pool
        layers = graph.model_runner.model.attention_layers['post']
        expected_kv = [(pool.get_key_buffer(layer.layer_id).index_select(0, kv_ids).clone(),
                        pool.get_value_buffer(layer.layer_id).index_select(0, kv_ids).clone())
                       for layer in layers]
        mapping.index_copy_(0, row_ids, saved_mapping)
        graph.decode_slots.allocation_cursor.copy_(saved_ring)
        logits = self.backend.replay(shape.key, shape.batch)
        error = _finite_max((float((logits[:n].float() - expected_normal.float()).abs().max()),
                            float((logits[n:].float() - expected_tree.float()).abs().max())), 'logits')
        # POST has no persistent hidden output. This metric is input-state
        # drift, not a trace of intermediate coda hidden activations.
        hidden_error = _finite_max((
            float((graph.recurrent_hidden_bank.index_select(0, state_ids).float()
                   - saved_hidden.float()).abs().max()),
            float((pending.hidden.float() - saved_tree.float()).abs().max()),
            float((pending.reference_injected.float() - saved_injected.float()).abs().max())), 'input hidden')
        kv_errors = []
        for layer, (key, value) in zip(layers, expected_kv, strict=True):
            for source, reference in ((pool.get_key_buffer(layer.layer_id), key),
                                       (pool.get_value_buffer(layer.layer_id), value)):
                kv_errors.append(float((source.index_select(0, kv_ids).float()
                                        - reference.float()).abs().max()))
        kv_error = _finite_max(kv_errors, 'KV')
        request.joint_post_checks = getattr(request, 'joint_post_checks', 0) + 1
        request.joint_post_logits_max_error = max(getattr(request, 'joint_post_logits_max_error', 0.), error)
        request.joint_post_kv_max_error = max(getattr(request, 'joint_post_kv_max_error', 0.), kv_error)
        request.joint_post_hidden_max_error = max(getattr(request, 'joint_post_hidden_max_error', 0.), hidden_error)
        if error != 0 or kv_error != 0 or hidden_error != 0:
            raise RuntimeError(f'joint post differs from original graphs: logits={error}, KV={kv_error}, input hidden={hidden_error}')
        return logits
