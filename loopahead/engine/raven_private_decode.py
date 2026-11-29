"""Independent ordinary-DECODE graphs for Raven private K-step work.

Weights / physical KV / persistent state banks are shared intentionally. All
mutable graph inputs, attention scratch, outputs and pinned uploads are private.
The non-atomic shared KV ring is consumed on the NORMAL stream before launch;
these graphs receive explicit reserved slots and never mutate its GPU cursor.
"""

from copy import copy
from dataclasses import dataclass
import os

import torch
from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode, CaptureHiddenMode
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from ..modeling.contracts import RecurrentState
from .graph_ops import allocate_decode_slots, copy_state_rows, update_request_mapping
from .metadata import DecodeStagingSlot, MetadataRow, payload_size, payload_views


def private_triton_backend(source, *, max_rows=None):
    if not isinstance(source, TritonAttnBackend):
        raise ValueError("private Raven DECODE currently requires Triton attention")
    source_rows = source.cuda_graph_num_kv_splits.numel()
    rows = source_rows if max_rows is None else max_rows
    if isinstance(rows, bool) or not isinstance(rows, int) or not 1 <= rows <= source_rows:
        raise ValueError('private attention rows must fit the source graph capacity')
    backend = copy(source)
    # Fresh graph state retains split policy/configuration, not scratch values.
    for name in ("kv_indptr", "qo_indptr", "mask_indptr", "window_kv_indptr"):
        tensor = getattr(source, name, None)
        if isinstance(tensor, torch.Tensor):
            setattr(backend, name, torch.zeros_like(tensor))
    backend.forward_metadata = None
    # Per-shape joint arenas only ever replay their exact batch width. Copying
    # the source's MAX ordinary width for each shape multiplies long-context
    # GQA split scratch by many unused rows (e.g. 64 instead of 9).
    # Split policy/context, row strides and all real-query math stay unchanged.
    backend.init_cuda_graph_state(rows, rows)
    return backend


@dataclass
class PrivateDecodeShape:
    batch: object
    payload: object
    cache_locs: object
    slots: object
    hidden: object
    injected: object
    backend: object
    key: object


@dataclass
class PrivateDecodeKShape:
    steps: tuple
    payload: object
    metadata_stride: int
    cache_locs: object
    backend: object
    key: object


def fill_private_metadata(destination, cursors, tokens, slots):
    """Fill a CPU payload exactly like DecodeStagingSlot, without K uploads."""
    values, original = payload_views(destination, len(cursors))
    values.numpy()[:] = [
        [cursor.req_pool_idx for cursor in cursors],
        [cursor.seq_len + 1 for cursor in cursors],
        [cursor.seq_len for cursor in cursors], list(tokens),
        [cursor.req_pool_idx if cursor.pending_parent_req_pool_idx is None
         else cursor.pending_parent_req_pool_idx for cursor in cursors],
        [0 if cursor.pending_parent_req_pool_idx is None else cursor.seq_len for cursor in cursors],
        list(slots), list(slots),
    ]
    original.numpy()[:] = [cursor.seq_len + 1 for cursor in cursors]


class RavenPrivateDecodeGraphs:
    def __init__(self, graph, max_width=None):
        if graph.model_runner.model.spec.family != "raven":
            raise ValueError("private DECODE graphs are Raven-only")
        if graph.model_runner.tp_group.world_size != 1:
            raise ValueError("private Raven DECODE requires TP=1 until collective scratch is isolated")
        self.graph = graph
        self.device = graph.input_ids.device
        self.stream = torch.cuda.Stream(device=self.device)
        self.attn = private_triton_backend(graph.attn_backend)
        self.backend = FullCudaGraphBackend(graph)  # Independent graph pool.
        self.shapes = {}
        self.staging = {}
        self.cycle_uses = {}
        self.fused_k = os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_FUSED_K", "0") == "1"
        self.stride = int(graph.model_runner.server_args.recurrent_step_size)
        self.k_shapes = {}
        self.k_staging = {}
        self.max_width = min(max_width or max(graph.role_batch_sizes["recurrent"]),
                             int(os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_STAIRCASE_MAX_LANES", "32")))
        if self.max_width < 1:
            raise ValueError("private DECODE width must be positive")
        # Only used for normal-stream ring consumption, never read by private
        # kernels. Stable buffers avoid per-role allocation / H2D markers.
        self.reservation_locs = torch.zeros(self.max_width * self.stride, dtype=torch.int64, device=self.device)
        self.reservation_markers = torch.zeros_like(self.reservation_locs)
        for role in ("recurrent", "post"):
            for width in graph.role_batch_sizes[role]:
                if width <= self.max_width:
                    self._capture(role, width)
        if self.fused_k:
            for width in graph.role_batch_sizes["recurrent"]:
                if width <= self.max_width:
                    self._capture_k(width)
        self._audit()

    def _capture(self, role, width):
        payload = torch.zeros(payload_size(width), dtype=torch.uint8, device=self.device)
        cache_locs = torch.zeros(width, dtype=torch.int64, device=self.device)
        shape = self._make_shape(role, width, payload, cache_locs)
        self._capture_function(shape.key, lambda: self._run_shape(shape, role), (shape,))
        self.shapes[(role, width)] = shape

    def _make_shape(self, role, width, payload, cache_locs):
        graph = self.graph
        values, original = payload_views(payload, width)
        values[MetadataRow.SEQUENCE_LENGTH].fill_(1)
        values[MetadataRow.MAPPING_COPY_LENGTH].fill_(-1)  # No capture map writes.
        original.fill_(1)
        hidden = torch.zeros((width, *graph.recurrent_hidden_bank.shape[1:]),
                             dtype=graph.recurrent_hidden_bank.dtype, device=self.device)
        injected = torch.zeros_like(hidden)
        slots = values[MetadataRow.STATE_INPUT]
        batch = ForwardBatch(
            forward_mode=ForwardMode.DECODE, batch_size=width,
            input_ids=values[MetadataRow.TOKEN], positions=values[MetadataRow.POSITION],
            req_pool_indices=values[MetadataRow.REQUEST], seq_lens=values[MetadataRow.SEQUENCE_LENGTH],
            orig_seq_lens=original, seq_lens_cpu=torch.ones(width, dtype=torch.int32),
            out_cache_loc=cache_locs, seq_lens_sum=width,
            spec_algorithm=SpeculativeAlgorithm.NONE, capture_hidden_mode=CaptureHiddenMode.NULL,
        )
        batch.recurrent_role = role
        batch.hidden_states, batch.injected = hidden, injected
        key = ShapeKey(size=width, variant_label=f"raven_private_decode_{role}")
        return PrivateDecodeShape(batch, payload, cache_locs, slots, hidden, injected, self.backend, key)

    def _run_shape(self, shape, role):
        graph, batch, model = self.graph, shape.batch, self.graph.model_runner.model
        values, _ = payload_views(shape.payload, batch.batch_size)
        copy_state_rows(graph.recurrent_hidden_bank, shape.hidden, shape.slots, gather=True)
        if role == "recurrent":
            copy_state_rows(graph.recurrent_injected_bank, shape.injected, shape.slots, gather=True)
            copy_state_rows(batch.input_ids, graph.recurrent_token_bank, shape.slots, gather=False)
            copy_state_rows(batch.positions, graph.recurrent_position_bank, shape.slots, gather=False)
        else:
            copy_state_rows(graph.recurrent_token_bank, batch.input_ids, shape.slots, gather=True)
            copy_state_rows(graph.recurrent_position_bank, batch.positions, shape.slots, gather=True)
        with forward_context(ForwardContext(attn_backend=self.attn)):
            if model.attention_layers[role]:
                update_request_mapping(graph.model_runner.req_to_token_pool.req_to_token,
                                       values[MetadataRow.REQUEST], values[MetadataRow.PARENT_REQUEST],
                                       values[MetadataRow.MAPPING_COPY_LENGTH], batch.positions, shape.cache_locs)
                self.attn.init_forward_metadata_out_graph(batch)
            state = RecurrentState(hidden=shape.hidden, injected=shape.injected, positions=batch.positions)
            if role == "recurrent":
                state = model.recurrent_executor(state, batch)
                copy_state_rows(state.hidden, graph.recurrent_hidden_bank,
                                values[MetadataRow.STATE_OUTPUT], gather=False)
                return state
            return model.post_executor(state, batch.input_ids, batch)

    def _capture_function(self, key, run_once, shapes):
        with graph_capture() as context:
            with self.backend.capture_session(context.stream):
                with forward_context(ForwardContext(attn_backend=self.attn)):
                    for shape in shapes:
                        if self.graph.model_runner.model.attention_layers[shape.batch.recurrent_role]:
                            self.attn.init_forward_metadata_out_graph(shape.batch, in_capture=True)
                self.backend.capture_one(key, run_once)

    def _capture_k(self, width):
        metadata_stride = (payload_size(width) + 7) // 8 * 8
        packed = torch.zeros(self.stride * (metadata_stride + width * 8), dtype=torch.uint8, device=self.device)
        cache = packed[self.stride * metadata_stride:].view(torch.int64).view(self.stride, width)
        steps = tuple(self._make_shape("recurrent", width,
                      packed[offset * metadata_stride:offset * metadata_stride + payload_size(width)], cache[offset])
                      for offset in range(self.stride))
        key = ShapeKey(size=width, variant_label=f"raven_private_decode_k{self.stride}")
        def run_once():
            state = None
            for shape in steps:
                state = self._run_shape(shape, "recurrent")
            return state
        self._capture_function(key, run_once, steps)
        self.k_shapes[width] = PrivateDecodeKShape(steps, packed, metadata_stride, cache, self.backend, key)

    def _audit(self):
        normal = self.graph
        for name in ("kv_indptr", "cuda_graph_kv_indices", "cuda_graph_attn_logits",
                     "cuda_graph_attn_lse", "cuda_graph_num_kv_splits"):
            private, public = getattr(self.attn, name), getattr(normal.attn_backend, name)
            if private.data_ptr() == public.data_ptr():
                raise RuntimeError(f"private DECODE aliases normal attention scratch: {name}")
        for shape in (*self.shapes.values(), *(step for shape in getattr(self, "k_shapes", {}).values() for step in shape.steps)):
            for private, public in ((shape.payload, normal.input_ids),
                                    (shape.cache_locs, normal.out_cache_loc)):
                if private.untyped_storage().data_ptr() == public.untyped_storage().data_ptr():
                    raise RuntimeError("private DECODE aliases public inputs")
            model = getattr(getattr(normal, "model_runner", None), "model", None)
            scratch = getattr(model, "_cuda_graph_inputs", {}).get(shape.hidden.shape[0]) if shape.hidden is not None else None
            if scratch is not None:
                for private, public in zip((shape.hidden, shape.injected), scratch, strict=True):
                    if public is not None and private.data_ptr() == public.data_ptr():
                        raise RuntimeError("private DECODE aliases model hidden/injected scratch")

    def begin(self):
        self.cycle_uses.clear()

    def reserve(self, role, cursors, tokens, slots):
        """CPU metadata + normal-stream ring reservation; no private execution."""
        width = len(cursors)
        shape = self.shapes[(role, width)]
        attention = bool(self.graph.model_runner.model.attention_layers[role])
        reserved = self.graph.decode_slots.allocate(width) if attention else [0] * width
        if attention:
            allocate_decode_slots(self.graph.decode_slots.free_slots,
                                  self.graph.decode_slots.allocation_cursor,
                                  self.reservation_markers[:width], self.reservation_locs[:width])
        key = (role, width)
        index = self.cycle_uses.get(key, 0)
        self.cycle_uses[key] = index + 1
        pool = self.staging.setdefault(key, [])
        if index == len(pool):
            pool.append((DecodeStagingSlot(width), torch.empty(width, dtype=torch.int64, pin_memory=True),
                         torch.cuda.Event()))
        staging, cache_host, upload_done = pool[index]
        # Reuse this CPU host slot only after its earlier upload, not after all
        # model compute. DecodeStagingSlot separately protects metadata uploads.
        if getattr(upload_done, "_private_pending", False):
            upload_done.synchronize()
        cache_host.copy_(torch.tensor(reserved, dtype=torch.int64))
        # Freeze cursor values now: Python seq_len will advance before replay.
        frozen = [copy(cursor) for cursor in cursors]
        for cursor, slot in zip(cursors, reserved, strict=True):
            if attention:
                cursor.owned_kv_slots.append(slot)
                cursor.seq_len += 1
                cursor.pending_parent_req_pool_idx = None
        return shape, staging, frozen, tuple(tokens), tuple(slots), cache_host, upload_done

    def replay(self, plan):
        shape, staging, cursors, tokens, slots, cache_host, upload_done = plan
        staging.stage(cursors, tokens, shape.payload, slots, slots)
        shape.cache_locs.copy_(cache_host, non_blocking=True)
        upload_done.record(self.stream)
        upload_done._private_pending = True
        return shape.backend.replay(shape.key, shape.batch)

    def reserve_k(self, cursors_by_step, tokens, slots):
        """One normal-ring allocation + one packed pinned source for all K."""
        if len(cursors_by_step) != self.stride or any(len(cursors) != len(tokens) for cursors in cursors_by_step):
            raise ValueError("fused private K graph requires an exact K x width batch")
        width = len(tokens)
        shape = self.k_shapes[width]
        count = width * self.stride
        reserved = self.graph.decode_slots.allocate(count)
        allocate_decode_slots(self.graph.decode_slots.free_slots, self.graph.decode_slots.allocation_cursor,
                              self.reservation_markers[:count], self.reservation_locs[:count])
        index = self.cycle_uses.get(("k", width), 0)
        self.cycle_uses[("k", width)] = index + 1
        pool = self.k_staging.setdefault(width, [])
        if index == len(pool):
            pool.append((torch.empty_like(shape.payload, device="cpu", pin_memory=True), torch.cuda.Event()))
        host, event = pool[index]
        if getattr(event, "_private_pending", False):
            event.synchronize()  # Protect only an earlier pinned upload.
        cache = host[self.stride * shape.metadata_stride:].view(torch.int64)
        cache.numpy()[:] = reserved
        for offset, cursors in enumerate(cursors_by_step):
            payload = host[offset * shape.metadata_stride:offset * shape.metadata_stride + payload_size(width)]
            fill_private_metadata(payload, cursors, tokens, slots)
            for cursor, slot in zip(cursors, reserved[offset * width:(offset + 1) * width], strict=True):
                cursor.owned_kv_slots.append(slot)
                cursor.seq_len += 1
                cursor.pending_parent_req_pool_idx = None
        return shape, host, event

    def replay_k(self, plan):
        shape, host, event = plan
        shape.payload.copy_(host, non_blocking=True)
        event.record(self.stream)
        event._private_pending = True
        return shape.backend.replay(shape.key, shape.steps[-1].batch)
