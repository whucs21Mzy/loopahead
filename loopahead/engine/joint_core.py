"""Ordinary wavefront and a ready q1 tree share one recurrent model batch.

Only the core's model work is merged. Ordinary state/KV ownership and private
tree ownership stay separate. Tree queries read prefix + ancestors, never
siblings or the other half of the batch. No stage is skipped or committed.
"""
from copy import copy
from contextlib import nullcontext
from dataclasses import dataclass, replace
import logging
import os
import math
from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode, CaptureHiddenMode
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from ..modeling.contracts import RecurrentState
from ..modeling.invariant_gemm import projection_tile, projection_tile_override
from .graph_ops import allocate_decode_slots, copy_state_rows, update_causal_request_mapping
from .metadata import DecodeStagingSlot, MetadataRow, payload_size, payload_views
from .raven_private_decode import private_triton_backend

logger = logging.getLogger(__name__)


def parse_m16_widths(value):
    """Explicit, measured physical widths; unseen shapes keep native policy."""
    if not value.strip():
        return frozenset()
    try:
        widths = tuple(int(part) for part in value.split(','))
    except ValueError as error:
        raise ValueError('joint M16 widths must be comma-separated integers') from error
    if len(set(widths)) != len(widths) or any(not 1 <= width <= 64 for width in widths):
        raise ValueError('joint M16 widths must be distinct values in 1..64')
    return frozenset(widths)


def validate_joint_rows(ordinary, tree_cursor, prefix, slots):
    """Reject aliasing before reserving or changing any live state."""
    if not ordinary or len(ordinary) != len(slots) or len(set(slots)) != len(slots):
        raise ValueError('joint core needs nonempty, distinct ordinary state rows')
    if any(slot < 0 for slot in slots) or prefix < 0:
        raise ValueError('invalid joint core state/prefix')
    rows = [cursor.req_pool_idx for cursor in ordinary]
    if len(set(rows)) != len(rows) or tree_cursor.req_pool_idx in rows:
        raise ValueError('ordinary and private tree KV destinations must be disjoint')
    if tree_cursor.pending_parent_req_pool_idx is not None:
        raise ValueError('joint tree prefix must be materialized before replay')


@triton.jit
def _fill_tree_indices(mapping, tree_request, prefix_ptr, slots, ancestors, sums,
                       indptr, indices, NORMAL: tl.constexpr, WIDTH: tl.constexpr,
                       STRIDE: tl.constexpr, TILE: tl.constexpr, GROUP_LENGTHS=None):
    row = tl.program_id(0)
    length = 1 if GROUP_LENGTHS is None else tl.load(GROUP_LENGTHS + NORMAL + row)
    if length > 0:
        terminal = row + length - 1
        prefix = tl.load(prefix_ptr)
        req = tl.load(tree_request)
        start = tl.load(indptr + NORMAL + row)
        count = tl.load(sums + terminal + 1) - tl.load(sums + terminal)
        offsets = tl.arange(0, 256)
        for tile in range(tl.cdiv(prefix, 256)):
            pos = tile * 256 + offsets
            val = tl.load(mapping + req * STRIDE + pos, mask=pos < prefix, other=0)
            tl.store(indices + start + pos, val, mask=pos < prefix)
        offsets = tl.arange(0, TILE)
        node = tl.load(ancestors + terminal * WIDTH + offsets, mask=offsets < count, other=0)
        val = tl.load(slots + node, mask=offsets < count, other=0)
        tl.store(indices + start + prefix + offsets, val, mask=offsets < count)


@dataclass
class JointCoreShape:
    normal: int
    tree: int
    payload: object
    cache: object
    hidden: object
    injected: object
    tree_hidden: object
    tree_injected: object
    ancestors: object
    sums: object
    prefix: object
    batch: object
    attn: object
    key: object = None
    group_attn: object = None


class RavenJointCoreGraphs:
    """Exact-width capture; unsupported widths keep the original dual stream."""
    family = 'raven'

    def __init__(self, graph):
        if (graph.model_runner.model.spec.family != self.family
                or graph.model_runner.tp_group.world_size != 1
                or not graph.tree_decode_attention
                or graph.model_runner.server_args.page_size != 1):
            raise ValueError(f'joint core requires {self.family} TP1/page1/per-node DECODE')
        if graph.attn_backend.sliding_window_size not in (None, -1, 0):
            raise ValueError('joint core does not support sliding-window attention')
        if (getattr(graph.model_runner.server_args, 'shallow_verify_consume', False)
                or int(os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_PATCH_BATCHES', '0'))
                or int(os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_COALESCED_PASSES', '0'))
                or int(os.environ.get('LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_CYCLES', '0'))):
            raise ValueError('joint q1 prototype requires the unpatched ordinary wavefront')
        self.graph = graph
        namespace = f'LOOPAHEAD_{self.family.upper()}_JOINT_Q1_'
        self.mode = os.environ.get(namespace + 'CORE', 'off')
        if self.mode not in ('off', 'joined', 'split'):
            raise ValueError('joint q1 core must be off/joined/split')
        self.m16_widths = parse_m16_widths(os.environ.get(namespace + 'M16_WIDTHS', ''))
        self.tile_ledger = os.environ.get(namespace + 'TILE_LEDGER', '0') == '1'
        self.native_tile_policy = os.environ.get('LOOPAHEAD_RAVEN_SMALL_GEMM_TILE', '16')
        if self.m16_widths:
            from ..modeling import invariant_gemm
            if self.family != 'raven' or self.mode != 'joined' or not invariant_gemm._installed:
                raise ValueError('joint M16 widths require Raven joined canonical small GEMM')
            if os.environ.get('LOOPAHEAD_RAVEN_JOINT_COST_DIR'):
                raise ValueError('fixed tile diagnostics require production M16 widths disabled')
            logger.warning('Raven joint core M16 physical widths=%s; other graphs retain native tile policy',
                           sorted(self.m16_widths))
        self.backend = FullCudaGraphBackend(graph)
        self.shapes = {}
        self.check = os.environ.get(namespace + 'CHECK', '0') == '1'
        self.require_exact_check = self.family == 'raven' or os.environ.get(namespace + 'CHECK_STRICT', '0') == '1'
        maximum = int(os.environ.get(namespace + 'MAX_NORMAL', '16'))
        if not 1 <= maximum <= 48:
            raise ValueError('joint normal width must be in 1..48')
        requested = os.environ.get(namespace + 'NORMAL_WIDTHS', '')
        selected = frozenset()
        if requested:
            try:
                values = tuple(int(value) for value in requested.split(','))
            except ValueError as error:
                raise ValueError('joint normal widths must be comma-separated integers') from error
            if len(set(values)) != len(values) or any(not 1 <= value <= maximum for value in values):
                raise ValueError('joint normal widths must be distinct values within MAX_NORMAL')
            available = set(graph.role_batch_sizes['recurrent'])
            if not set(values).issubset(available):
                raise ValueError('joint normal width is unavailable in the ordinary graph set')
            selected = frozenset(values)
        requested_trees = os.environ.get(namespace + 'TREE_WIDTHS', '')
        selected_trees = frozenset()
        if requested_trees:
            try:
                values = tuple(int(value) for value in requested_trees.split(','))
            except ValueError as error:
                raise ValueError('joint tree widths must be comma-separated integers') from error
            if len(set(values)) != len(values) or not set(values).issubset(graph.q1_tree_graph_widths):
                raise ValueError('joint tree widths must be distinct captured tree widths')
            selected_trees = frozenset(values)
        for normal in graph.role_batch_sizes['recurrent']:
            for tree in graph.q1_tree_graph_widths:
                if (normal <= maximum and normal + tree <= 64
                        and (not selected or normal in selected)
                        and (not selected_trees or tree in selected_trees)):
                    self._capture(normal, tree)
        self.cycle = None
        if self.family == 'raven' and (os.environ.get('LOOPAHEAD_RAVEN_JOINT_Q1_K', '0') == '1'
                or os.environ.get('LOOPAHEAD_RAVEN_JOINT_Q1_K_CAPTURE', '0') == '1'):
            from .joint_core_k import RavenJointCoreKGraphs
            self.cycle = RavenJointCoreKGraphs(self)

    def supports(self, normal, tree):
        return self.mode != 'off' and (normal, tree) in self.shapes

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
        batch.recurrent_role = 'recurrent'
        attn = private_triton_backend(graph.attn_backend, max_rows=width)
        injected = torch.zeros_like(hidden) if graph.recurrent_injected_bank is not None else None
        shape = JointCoreShape(normal, tree, payload, cache, hidden, injected,
            torch.zeros_like(hidden[:tree]), None if injected is None else torch.zeros_like(hidden[:tree]),
            torch.zeros((tree, tree), dtype=torch.int32, device=device),
            torch.arange(tree + 1, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device), batch, attn)
        from .causal_group_attention import configure_joint_group_attention
        shape.group_attn = configure_joint_group_attention(graph, width)
        # Production may omit the inactive split control, retaining every
        # requested joined width and K-step graph. Diagnostics still need both.
        capture_controls = os.environ.get('LOOPAHEAD_JOINT_CAPTURE_CONTROLS', '1') == '1'
        modes = ('joined', 'split') if capture_controls or self.check or self.mode == 'off' else (self.mode,)
        for mode in modes:
            key = ShapeKey(size=width, variant_label=f'joint_q1_{normal}_{tree}_{mode}')
            with graph_capture() as context:
                with self.backend.capture_session(context.stream):
                    attn.init_forward_metadata_out_graph(batch, in_capture=True)
                    self.backend.capture_one(key, lambda: self._run(shape, mode))
            if mode == self.mode:
                shape.key = key
        self.shapes[(normal, tree)] = shape

    def _run(self, shape, mode, *, gather=True, scatter=True, model_forward=None):
        graph, n, t = self.graph, shape.normal, shape.tree
        batch = shape.batch
        group_attn = getattr(shape, 'group_attn', None)
        attn = group_attn if mode == 'joined' and group_attn is not None else shape.attn
        values, _ = payload_views(shape.payload, n + t)
        slots = values[MetadataRow.STATE_INPUT]
        if gather:
            copy_state_rows(graph.recurrent_hidden_bank, shape.hidden, slots, gather=True)
            if shape.injected is not None:
                copy_state_rows(graph.recurrent_injected_bank, shape.injected, slots, gather=True)
            shape.hidden[n:].copy_(shape.tree_hidden)
            if shape.injected is not None:
                shape.injected[n:].copy_(shape.tree_injected)
            copy_state_rows(batch.input_ids[:n], graph.recurrent_token_bank, slots[:n], gather=False)
            copy_state_rows(batch.positions[:n], graph.recurrent_position_bank, slots[:n], gather=False)
        allocate_decode_slots(graph.decode_slots.free_slots, graph.decode_slots.allocation_cursor,
                              values[MetadataRow.MAPPING_COPY_LENGTH, :n], shape.cache[:n])
        update_causal_request_mapping(graph.model_runner.req_to_token_pool.req_to_token,
            values[MetadataRow.REQUEST, :n], values[MetadataRow.PARENT_REQUEST, :n],
            values[MetadataRow.MAPPING_COPY_LENGTH, :n], batch.positions[:n], shape.cache[:n])
        if attn is group_attn:
            batch.loopahead_group_parents = values[MetadataRow.PARENT_REQUEST]
            batch.loopahead_group_copies = values[MetadataRow.MAPPING_COPY_LENGTH]
            batch.loopahead_group_pack_rows = n
        attn.init_forward_metadata_out_graph(batch)
        grouped = getattr(attn, 'loopahead_group_attention', None)
        _fill_tree_indices[(t,)](attn.req_to_token, batch.req_pool_indices[n:], shape.prefix,
            shape.cache[n:], shape.ancestors, shape.sums,
            attn.kv_indptr if grouped is None else grouped.indptr, attn.cuda_graph_kv_indices,
            n, t, attn.req_to_token.stride(0), triton.next_power_of_2(t),
            None if grouped is None else grouped.lengths)
        if model_forward is None:
            self._forward_model(shape, mode)
        else:
            model_forward(shape, mode)
        if scatter:
            copy_state_rows(shape.hidden, graph.recurrent_hidden_bank,
                            values[MetadataRow.STATE_OUTPUT], gather=False)
            shape.tree_hidden.copy_(shape.hidden[n:])
        return RecurrentState(shape.hidden, batch.positions, shape.injected)

    def _forward_model(self, shape, mode):
        """Model and partition-save kernels, without timeline/state staging.

        Kept as the same callable for production captures and fixed-state
        diagnostic captures; this does not skip a layer or core iteration.
        """
        graph, n, t = self.graph, shape.normal, shape.tree
        batch = shape.batch
        group_attn = getattr(shape, 'group_attn', None)
        attn = group_attn if mode == 'joined' and group_attn is not None else shape.attn
        metadata = attn.forward_metadata
        intervals = ((0, n + t),) if mode == 'joined' else ((0, n), (n, n + t))
        # This executes during capture, not graph replay. Both single-step
        # and K graphs use the exact N+T physical model width. Split controls,
        # standalone ordinary/tree graphs and unmeasured widths stay native.
        tile_context = (projection_tile_override(16)
                        if mode == 'joined' and n+t in getattr(self, 'm16_widths', ()) else nullcontext())
        with tile_context, forward_context(ForwardContext(attn_backend=attn)):
            for begin, end in intervals:
                part = copy(batch)
                part.batch_size = end - begin
                for field in ('input_ids', 'positions', 'req_pool_indices', 'seq_lens',
                              'orig_seq_lens', 'out_cache_loc'):
                    setattr(part, field, getattr(batch, field)[begin:end])
                attn.forward_metadata = replace(metadata,
                    kv_indptr=metadata.kv_indptr[begin:end + 1],
                    attn_logits=metadata.attn_logits[begin:end], attn_lse=metadata.attn_lse[begin:end],
                    num_kv_splits=metadata.num_kv_splits[begin:end])
                state = graph.model_runner.model.recurrent_executor(RecurrentState(
                    shape.hidden[begin:end], part.positions,
                    None if shape.injected is None else shape.injected[begin:end]), part)
                # Save partitions before the next forward's output is reused.
                shape.hidden[begin:end].copy_(state.hidden)
        attn.forward_metadata = metadata
        return RecurrentState(shape.hidden, batch.positions, shape.injected)

    def record_tile_work(self, request, normal, tree, steps):
        """Optional CPU-only counters; no diagnostic forward or GPU readback."""
        if not getattr(self, 'tile_ledger', False) or self.mode != 'joined':
            return
        width = normal+tree
        tile = 16 if width in self.m16_widths else projection_tile(width, self.native_tile_policy)
        if not hasattr(request, 'joint_core_tile_width_counts'):
            request.joint_core_tile_width_counts = {}
        key = f'{normal}+{tree}:M{tile}'
        counts = request.joint_core_tile_width_counts.setdefault(key, [0,0,0])
        counts[0] += 1
        counts[1] += steps
        counts[2] += steps*width

    def execute(self, request, pending, cursors, views, tokens, slots):
        graph, n, t = self.graph, len(tokens), pending.graph_width
        shape = self.shapes[(n, t)]
        stage = pending.joint_core_steps
        ouro = getattr(pending, 'joint_ouro', False)
        record = (('core', 0, pending.cursor, pending.prefix, pending.reserved) if ouro
                  else pending.raven_parallel_roles[stage + 1])
        role, actual_stage, tree_cursor, prefix, _ = record
        if role != 'core' or actual_stage != stage:
            raise RuntimeError('joint q1 core role order mismatch')
        validate_joint_rows(cursors, tree_cursor, prefix, slots)
        # Prefix and every tree role's reserved slots remain owned by pending.
        depths = (*pending.tree.depths, *((0,) * (t - pending.tree.node_count)))
        tree_views = [SimpleNamespace(req_pool_idx=tree_cursor.req_pool_idx,
            seq_len=prefix + depth, pending_parent_req_pool_idx=None) for depth in depths]
        if getattr(shape, 'group_attn', None) is not None:
            from .causal_group_attention import joint_tree_views
            tree_views = joint_tree_views(pending.tree, n, t, tree_cursor.req_pool_idx, prefix)
        staging = request.batches._acquire(('joint_core', n, t), lambda: DecodeStagingSlot(n + t))
        staging.stage([*views, *tree_views], [*tokens, *pending.joint_ids], shape.payload,
                      [*slots, *([-1] * t)], [*slots, *([-1] * t)])
        reserved = graph.decode_slots.allocate(n)
        if not stage and pending.joint_pre_done is not None:
            torch.cuda.current_stream(graph.input_ids.device).wait_event(pending.joint_pre_done)
        if not getattr(self, 'inline_pre', False):
            shape.tree_hidden.copy_(pending.hidden)
        if shape.tree_injected is not None:
            shape.tree_injected.copy_(pending.reference_injected)
        shape.ancestors.copy_(pending.joint_ancestors)
        shape.sums.copy_(pending.joint_sums)
        shape.prefix.fill_(prefix)
        shape.cache[n:].copy_(pending.joint_metadata[0 if ouro else stage + 1][2])
        probe = getattr(self, 'fixed_state_probe', None)
        if probe is not None:
            probe.run(request, pending, shape, slots, reserved)
        projection_probe = getattr(self, 'projection_probe', None)
        if projection_probe is not None:
            projection_probe.run(request, pending, shape, slots, reserved)
        if self.check and request.joint_core_calls == 1:
            output = self._compare(request, shape, slots, reserved, record[-1])
        else:
            output = self.backend.replay(shape.key, shape.batch)
        # A different width may reuse its own inputs next cycle. Snapshot tree
        # state into task-owned tensors, without changing any ordinary stage.
        if pending.hidden is None:
            pending.hidden = shape.tree_hidden.clone()
        else:
            pending.hidden.copy_(shape.tree_hidden)
        if getattr(self, 'inline_post', False):
            # This backend's graph pool is independent of the ordinary/post
            # pools. The single pending-tree lifecycle consumes logits before
            # the next shared-core replay; hidden is separately task-owned.
            pending.q1_logits = output[1]
            pending.joint_post_inline = True
        for cursor, slot in zip(cursors, reserved, strict=True):
            cursor.owned_kv_slots.append(slot)
            cursor.seq_len += 1
            cursor.pending_parent_req_pool_idx = None
        pending.joint_core_steps += 1
        self.record_tile_work(request, n, t, 1)
        return shape.batch

    def _compare(self, request, shape, slots, reserved, tree_reserved):
        """Diagnostic only: exact same input, slots and role prefixes twice.

        Split and joined graphs contain identical staging/mapping code; only
        the model's row grouping differs. Synchronization stays out of timing
        arms. The final replay leaves exactly one iteration's state/KV behind.
        """
        graph = self.graph
        device = shape.hidden.device
        state_ids = torch.tensor(slots, device=device)
        kv_ids = torch.tensor([*reserved, *tree_reserved], device=device)
        if len(set((*reserved, *tree_reserved))) != kv_ids.numel():
            raise RuntimeError('joint core physical KV slots alias')
        values, _ = payload_views(shape.payload, shape.normal + shape.tree)
        row_ids = values[MetadataRow.REQUEST, :shape.normal].clone()
        mapping = graph.model_runner.req_to_token_pool.req_to_token
        saved_mapping = mapping.index_select(0, row_ids).clone()
        saved_hidden = graph.recurrent_hidden_bank.index_select(0, state_ids).clone()
        saved_tree = shape.tree_hidden.clone()
        saved_ring = graph.decode_slots.allocation_cursor.clone()
        split_key = ShapeKey(size=shape.normal + shape.tree,
                            variant_label=f'joint_q1_{shape.normal}_{shape.tree}_split')
        self.backend.replay(split_key, shape.batch)
        expected = shape.hidden.clone()
        pool = graph.model_runner.token_to_kv_pool
        layers = graph.model_runner.model.attention_layers['recurrent']
        expected_kv = [(pool.get_key_buffer(layer.layer_id).index_select(0, kv_ids).clone(),
                        pool.get_value_buffer(layer.layer_id).index_select(0, kv_ids).clone())
                       for layer in layers]
        mapping.index_copy_(0, row_ids, saved_mapping)
        graph.recurrent_hidden_bank.index_copy_(0, state_ids, saved_hidden)
        graph.decode_slots.allocation_cursor.copy_(saved_ring)
        shape.tree_hidden.copy_(saved_tree)
        output = self.backend.replay(shape.key, shape.batch)
        hidden_error = float((shape.hidden.float() - expected.float()).abs().max())
        kv_error = 0.
        for layer, (key, value) in zip(layers, expected_kv, strict=True):
            for source, reference in ((pool.get_key_buffer(layer.layer_id), key),
                                       (pool.get_value_buffer(layer.layer_id), value)):
                error = float((source.index_select(0, kv_ids).float()
                               - reference.float()).abs().max())
                if not math.isfinite(error):
                    raise RuntimeError(f'joint core non-finite KV difference: {error}')
                kv_error = max(kv_error, error)
        request.joint_core_checks = getattr(request, 'joint_core_checks', 0) + 1
        request.joint_core_hidden_max_error = max(getattr(request, 'joint_core_hidden_max_error', 0.), hidden_error)
        request.joint_core_kv_max_error = max(getattr(request, 'joint_core_kv_max_error', 0.), kv_error)
        if (not math.isfinite(hidden_error) or not math.isfinite(kv_error)
                or (getattr(self, 'require_exact_check', True) and (hidden_error != 0 or kv_error != 0))):
            raise RuntimeError(f'joint core differs from split: hidden={hidden_error}, KV={kv_error}')
        return output
