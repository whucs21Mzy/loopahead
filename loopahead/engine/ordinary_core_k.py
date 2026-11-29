"""Ordinary Raven DECODE: K causal roles, one upload and one graph launch.

Runs on the caller's normal stream; no private wavefront or extra model rows.
Each role retains its own cursor, KV allocation and native decode attention.
"""
from dataclasses import dataclass
import logging
import os

import torch
from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode, CaptureHiddenMode
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from .metadata import MetadataRow, _PinnedUploadSlot, payload_size, payload_views
from .ordinary_causal import causal_cursor_views

logger = logging.getLogger(__name__)


def selected_core_k_widths(available, maximum, extra=''):
    """Capture only explicit, already-supported widths; never pad live rows."""
    if type(maximum) is not int or maximum < 1:
        raise ValueError('ordinary core K max width must be positive')
    available = tuple(available)
    try:
        additional = set(int(value.strip()) for value in extra.split(',') if value.strip())
    except ValueError as exc:
        raise ValueError('ordinary K extra widths must be integer widths') from exc
    if any(value < 1 or value not in available for value in additional):
        raise ValueError('ordinary K extra width lacks an existing recurrent role graph')
    return tuple(width for width in available if width <= maximum or width in additional)


def fill_core_metadata(payload, cursors, tokens, slots):
    """Pack one role's pre-append cursor values, without touching its ownership."""
    width = len(tokens)
    if len(cursors) != width or len(slots) != width:
        raise ValueError('ordinary K metadata row count mismatch')
    rows, original = payload_views(payload, width)
    lengths = [cursor.seq_len + 1 for cursor in cursors]
    rows.numpy()[:] = [
        [cursor.req_pool_idx for cursor in cursors], lengths,
        [cursor.seq_len for cursor in cursors], list(tokens),
        [cursor.req_pool_idx if cursor.pending_parent_req_pool_idx is None
         else cursor.pending_parent_req_pool_idx for cursor in cursors],
        [0 if cursor.pending_parent_req_pool_idx is None else cursor.seq_len for cursor in cursors],
        list(slots), list(slots),
    ]
    original.numpy()[:] = lengths


def commit_core_cursors(cursors_by_step, reserved):
    """Record exactly the slots consumed in graph order, after successful launch."""
    width = len(cursors_by_step[0])
    if len(reserved) != len(cursors_by_step) * width or any(len(cursors) != width for cursors in cursors_by_step):
        raise ValueError('ordinary K reservation count mismatch')
    for offset, cursors in enumerate(cursors_by_step):
        for cursor, slot in zip(cursors, reserved[offset * width:(offset + 1) * width], strict=True):
            cursor.owned_kv_slots.append(slot)
            cursor.seq_len += 1
            cursor.pending_parent_req_pool_idx = None


class CoreKUpload(_PinnedUploadSlot):
    def __init__(self, shape):
        super().__init__()
        self.host = torch.empty_like(shape.payload, device='cpu', pin_memory=True)


@dataclass
class CoreKShape:
    payload: object
    metadata_stride: int
    batches: tuple
    key: object
    probe_hidden: object = None


@dataclass
class PreparedCoreK:
    shape: object
    cursors: object
    views: object
    reserved: object


class RavenOrdinaryCoreKGraphs:
    def __init__(self, graph, *, stride=None, max_width=None, causal=False, carry=None):
        model = graph.model_runner.model
        if model.spec.family != 'raven' or graph.model_runner.tp_group.world_size != 1:
            raise ValueError('ordinary core K currently requires Raven TP=1')
        if not isinstance(graph.attn_backend, TritonAttnBackend) or graph.singleton_verify_attention:
            raise ValueError('ordinary core K requires native Triton DECODE attention')
        if (graph.model_runner.server_args.enable_lora or graph.model_runner.server_args.enable_torch_compile
                or graph.q1_layer_trace_enabled or hasattr(graph, 'q1_attn_normal_trace')):
            raise ValueError('ordinary core K does not support LoRA/torch.compile/attention traces')
        self.graph = graph
        self.stride = int(graph.model_runner.server_args.recurrent_step_size if stride is None else stride)
        self.causal = causal
        if self.stride < 2:
            raise ValueError('ordinary core K requires K >= 2')
        # Causal metadata is rebuilt for EVERY core role. Only hidden/injected
        # tensors carry between those roles; no KV readiness check is bypassed.
        # Other causal callers include patch/private graphs. Keep their old
        # default (no carry); only the normal wavefront opts in explicitly.
        self.carry = (not causal and os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_K_CARRY', '0') == '1'
                      if carry is None else bool(carry))
        self.probe = os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_K_PROBE', '0') == '1'
        self.probe_strict = os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_K_PROBE_STRICT', '0') == '1'
        self.probe_causal = os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_K_PROBE_CAUSAL', '0') == '1'
        self.probe_min_width = int(os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_K_PROBE_MIN_WIDTH', '1' if causal else '8'))
        self.backend = FullCudaGraphBackend(graph)
        self.shapes = {}
        max_width = int(os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_K_MAX_WIDTH', '32')) if max_width is None else max_width
        for width in selected_core_k_widths(graph.role_batch_sizes['recurrent'], max_width,
                os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_K_EXTRA_WIDTHS', '')):
            self._capture(width)
        self.marginal_probe = None
        directory = os.environ.get('LOOPAHEAD_ORDINARY_REPAIR_MARGIN_DIR')
        if directory:
            from .repair_marginal_probe import RepairMarginalProbe
            self.marginal_probe = RepairMarginalProbe(self,directory)

    def _capture(self, width):
        graph = self.graph
        metadata_stride = (payload_size(width) + 7) // 8 * 8
        packed = torch.zeros(metadata_stride * self.stride, dtype=torch.uint8, device=graph.input_ids.device)
        batches = []
        for offset in range(self.stride):
            values, original = payload_views(packed[offset * metadata_stride:offset * metadata_stride + payload_size(width)], width)
            values[MetadataRow.SEQUENCE_LENGTH].fill_(1)
            values[MetadataRow.MAPPING_COPY_LENGTH].fill_(-1)
            values[MetadataRow.STATE_INPUT].copy_(torch.arange(width, device=packed.device))
            values[MetadataRow.STATE_OUTPUT].copy_(values[MetadataRow.STATE_INPUT])
            original.fill_(1)
            batch = ForwardBatch(
                forward_mode=ForwardMode.DECODE, batch_size=width,
                input_ids=graph.input_ids[:width], positions=graph.positions[:width],
                req_pool_indices=graph.req_pool_indices[:width], seq_lens=graph.seq_lens[:width],
                orig_seq_lens=original, seq_lens_cpu=torch.ones(width, dtype=torch.int32),
                out_cache_loc=graph.out_cache_loc[:width], seq_lens_sum=width,
                spec_algorithm=SpeculativeAlgorithm.NONE, capture_hidden_mode=CaptureHiddenMode.NULL)
            batch.recurrent_role = 'recurrent'
            if getattr(graph, 'causal_group_attn_backend', None) is not None:
                batch.loopahead_attn_backend = graph.causal_group_attn_backend
            batches.append(batch)
        key = ShapeKey(size=width, variant_label=f'raven_ordinary_core_k{self.stride}_causal{int(self.causal)}')
        shape = CoreKShape(packed, metadata_stride, tuple(batches), key)
        if self.probe:
            shape.probe_hidden = torch.empty((self.stride,width,*graph.recurrent_hidden_bank.shape[1:]),
                dtype=graph.recurrent_hidden_bank.dtype, device=packed.device)
        with graph_capture() as context:
            with self.backend.capture_session(context.stream):
                with forward_context(ForwardContext(attn_backend=graph.attn_backend)):
                    graph.attn_backend.init_forward_metadata_out_graph(batches[0], in_capture=True)
                    self.backend.capture_one(key, lambda: self._run(shape, width))
        self.shapes[width] = shape

    def _run(self, shape, width):
        graph, model = self.graph, self.graph.model_runner.model
        state = None
        original = graph.recurrent_metadata_banks[('recurrent', width)]
        try:
            for offset, batch in enumerate(shape.batches):
                # Capture the EXACT native preamble, buffer dtypes, split policy
                # and model entry point. This Python rebinding runs only during
                # warmup/capture, never during replay or another graph's runtime.
                graph.recurrent_metadata_banks[('recurrent', width)] = shape.payload[
                    offset * shape.metadata_stride:offset * shape.metadata_stride + payload_size(width)]
                graph._capture_staged_metadata(width, 'recurrent', batch.input_ids, batch.positions, batch)
                if offset == 0 or not self.carry:
                    graph._capture_state_inputs(width, 'recurrent', batch)
                    graph._capture_token_position_transfer(width, 'recurrent', batch.input_ids, batch.positions)
                else:
                    batch.hidden_states, batch.injected = state.hidden, state.injected
                graph._capture_mapping_and_attention_preamble(batch)
                grouped = getattr(batch, 'loopahead_attn_backend', None)
                if grouped is not None:
                    with forward_context(ForwardContext(attn_backend=grouped)):
                        state = model.forward(batch.input_ids, batch.positions, batch)
                else:
                    state = model.forward(batch.input_ids, batch.positions, batch)
                if shape.probe_hidden is not None:
                    shape.probe_hidden[offset].copy_(state.hidden)
                if state.hidden.dtype != graph.recurrent_hidden_bank.dtype or not state.hidden.is_contiguous():
                    raise ValueError('ordinary K carry requires native contiguous bank-dtype hidden')
                if offset == self.stride - 1 or not self.carry:
                    graph._capture_state_scatter(width, 'recurrent', state)
        finally:
            graph.recurrent_metadata_banks[('recurrent', width)] = original
        return state

    def prepare(self, request, start_stages, tokens, branches, parents, slots):
        """Stage/reserve without replay; core then post retain allocation order."""
        width = len(tokens)
        if len(set(slots)) != width:
            raise ValueError('ordinary K state slots must be unique')
        shape = self.shapes[width]
        if self.causal:
            absolute = request._ordinary_causal_positions
            if absolute is None:
                raise ValueError('causal multi-step graph requires ordinary absolute positions')
            pairs = [causal_cursor_views(request.branch_manager, 'core',
                     [stage + offset for stage in start_stages], branches, parents,
                     [absolute[branch] for branch in branches]) for offset in range(self.stride)]
            cursors_by_step = [pair[0] for pair in pairs]
            views_by_step = [pair[1] for pair in pairs]
        else:
            cursors_by_step = [request.branch_manager.get_or_create_cursors(
                'core', [stage + offset for stage in start_stages], branches, parents)
                for offset in range(self.stride)]
            views_by_step = cursors_by_step
        # Native K never changes a lane's input token position. If a cursor is
        # misaligned, carrying token/position across K is not a valid shortcut.
        positions = [cursor.seq_len for cursor in cursors_by_step[0]]
        if any([cursor.seq_len for cursor in cursors] != positions for cursors in cursors_by_step[1:]):
            raise RuntimeError('ordinary K role cursor positions disagree')
        upload = request.batches._acquire(('ordinary_k', width, self.stride, self.causal), lambda: CoreKUpload(shape))
        upload._wait_for_upload()
        for offset, cursors in enumerate(views_by_step):
            payload = upload.host[offset * shape.metadata_stride:offset * shape.metadata_stride + payload_size(width)]
            fill_core_metadata(payload, cursors, tokens, slots)
        reserved = self.graph.decode_slots.allocate(width * self.stride)
        shape.payload.copy_(upload.host, non_blocking=True)
        upload._record_upload(shape.payload.device)
        return PreparedCoreK(shape, cursors_by_step, views_by_step, reserved)

    def execute(self, request, start_stages, tokens, branches, parents, slots):
        prepared = self.prepare(request, start_stages, tokens, branches, parents, slots)
        if self.marginal_probe is not None:
            self.marginal_probe.run(request,prepared,slots,branches,start_stages)
        shape = prepared.shape
        width = len(tokens)
        virtual_rows = (sum(cursor.pending_parent_req_pool_idx is not None
                            and cursor.pending_parent_req_pool_idx < 0
                            for cursors in prepared.views for cursor in cursors)
                        if self.probe and self.probe_causal else 0)
        if (self.probe and not getattr(request, '_ordinary_core_k_probed', False)
                and width >= min(self.probe_min_width, max(self.shapes))
                and (not self.probe_causal or virtual_rows)):
            self._compare_native(request, shape, prepared.views, prepared.reserved, slots)
            request._ordinary_core_k_probed = True
        else:
            self.backend.replay(shape.key, shape.batches[-1])
        commit_core_cursors(prepared.cursors, prepared.reserved)
        return shape.batches[-1]

    def _compare_native(self, request, shape, cursors_by_step, reserved, slots):
        """Diagnostic only: replay identical roles/input/KV slots by both paths.

        No second CPU reservation or ownership advance. Restore mapping/state/
        GPU ring cursor before candidate; overwrite the same append slots.
        Intentionally synchronous and NEVER enabled in a performance arm.
        """
        graph = self.graph
        width = len(slots)
        mapping = graph.model_runner.req_to_token_pool.req_to_token
        rows = sorted({row for cursors in cursors_by_step for cursor in cursors
                       for row in (cursor.req_pool_idx, cursor.pending_parent_req_pool_idx)
                       if row is not None and row >= 0})
        row_ids = torch.tensor(rows, device=mapping.device)
        state_ids = torch.tensor(slots, device=mapping.device)
        kv_ids = torch.tensor(reserved, device=mapping.device)
        tree_stream = getattr(graph, 'q1_tree_stream', None)
        if tree_stream is not None:
            torch.cuda.current_stream().wait_stream(tree_stream)
        saved_hidden = graph.recurrent_hidden_bank.index_select(0, state_ids).clone()
        saved_injected = graph.recurrent_injected_bank.index_select(0, state_ids).clone()
        saved_ring = graph.decode_slots.allocation_cursor.clone()
        saved_mapping = mapping.index_select(0, row_ids).clone()
        source = graph.direct_graph_payload('recurrent', width)
        key = graph.recurrent_graph_keys[('recurrent', width, None)]
        native_steps = []
        for offset, batch in enumerate(shape.batches):
            source.copy_(shape.payload[offset * shape.metadata_stride:
                                       offset * shape.metadata_stride + payload_size(width)])
            graph.backend.replay(key, batch)
            native_steps.append(graph.recurrent_hidden_bank.index_select(0,state_ids).clone())
        native_hidden = graph.recurrent_hidden_bank.index_select(0, state_ids).clone()
        pool = graph.model_runner.token_to_kv_pool
        layers = graph.model_runner.model.attention_layers['recurrent']
        native_kv = [(pool.get_key_buffer(layer.layer_id).index_select(0, kv_ids).clone(),
                      pool.get_value_buffer(layer.layer_id).index_select(0, kv_ids).clone())
                     for layer in layers]
        graph.recurrent_hidden_bank.index_copy_(0, state_ids, saved_hidden)
        graph.recurrent_injected_bank.index_copy_(0, state_ids, saved_injected)
        graph.decode_slots.allocation_cursor.copy_(saved_ring)
        mapping.index_copy_(0, row_ids, saved_mapping)
        self.backend.replay(shape.key, shape.batches[-1])
        hidden_error = (graph.recurrent_hidden_bank.index_select(0, state_ids).float()
                        - native_hidden.float()).abs().max().item()
        kv_error = 0.0
        for layer, (keys, values) in zip(layers, native_kv, strict=True):
            for buffer, expected in ((pool.get_key_buffer(layer.layer_id), keys),
                                     (pool.get_value_buffer(layer.layer_id), values)):
                kv_error = max(kv_error, (buffer.index_select(0, kv_ids).float() - expected.float()).abs().max().item())
        request.ordinary_core_probe_hidden_error = hidden_error
        request.ordinary_core_probe_kv_error = kv_error
        errors = [(actual.float()-expected.float()).abs().max().item()
                  for actual,expected in zip(shape.probe_hidden,native_steps,strict=True)]
        request.ordinary_core_probe_first_hidden_error = errors[0]
        logger.warning('ordinary_core_k_probe width=%d K=%d carry=%s hidden_max_error=%g kv_max_error=%g',
                       width, self.stride, self.carry, hidden_error, kv_error)
        logger.warning('ordinary_core_k_probe step_hidden_errors=%s', errors)
        logger.warning('ordinary_core_k_probe causal=%s virtual_parent_rows=%d', self.causal,
                       sum(cursor.pending_parent_req_pool_idx is not None
                           and cursor.pending_parent_req_pool_idx < 0
                           for cursors in cursors_by_step for cursor in cursors))
        if self.probe_strict and (hidden_error != 0 or kv_error != 0 or any(errors)):
            raise RuntimeError(f'ordinary K graph numerical mismatch: hidden={hidden_error}, '
                               f'KV={kv_error}, intermediate={errors}')
