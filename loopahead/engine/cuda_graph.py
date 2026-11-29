"""Capture and replay exact-width CUDA graphs for LoopAhead's three model roles.

Capture records metadata copies, lane-state transfers, optional KV mapping and
attention setup, and model execution. Replay runs those GPU operations without
calling the Python capture helpers again. DecodeBatchPool uploads each role's
packed metadata before RecurrentRequest calls execute_exact().
"""

import logging
import os
from collections.abc import Callable, Iterable
from copy import copy
from types import SimpleNamespace
from typing import Any

import torch

from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
    FullCudaGraphBackend,
)
# These modules are already imported by DecodeCudaGraphRunner above; using their
# concrete types does not introduce a new SGLang initialization path.
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.runner.shape_key import ShapeKey

from ..modeling.contracts import RecurrentState
from .branching.decode_slots import DecodeSlotPool
from .block_stage_plan import Q1BlockStagePlan
from .decode_tree_attention import configure_decode_tree_attention
from .tree_survival import capture_tree_widths
from .graph_ops import (
    allocate_decode_slots,
    copy_state_rows,
    update_request_mapping,
    update_causal_request_mapping,
)
from .metadata import MetadataRow, payload_size, payload_views

logger = logging.getLogger(__name__)


def _allocate_q1_layer_trace(model, batch_width: int) -> dict[str, torch.Tensor]:
    """Allocate opt-in per-layer recurrent traces for one graph shape."""
    blocks = model.recurrent_executor.blocks
    parameter = next(model.parameters())
    hidden_size = model.config.hidden_size
    layer_count = len(blocks)
    device, dtype = parameter.device, parameter.dtype
    trace = {
        "block_input": torch.zeros(
            (layer_count, batch_width, hidden_size), device=device, dtype=dtype
        ),
        "attention_input": torch.zeros(
            (layer_count, batch_width, hidden_size), device=device, dtype=dtype
        ),
        "qkv_pre_rope": torch.zeros(
            (layer_count, batch_width,
             blocks[0].self_attn.q_size + 2 * blocks[0].self_attn.kv_size),
            device=device, dtype=dtype,
        ),
        "q": torch.zeros(
            (layer_count, batch_width,
             blocks[0].self_attn.attn.tp_q_head_num * blocks[0].self_attn.attn.head_dim),
            device=device, dtype=dtype,
        ),
        "k": torch.zeros(
            (layer_count, batch_width,
             blocks[0].self_attn.attn.tp_k_head_num * blocks[0].self_attn.attn.head_dim),
            device=device, dtype=dtype,
        ),
        "v": torch.zeros(
            (layer_count, batch_width,
             blocks[0].self_attn.attn.tp_v_head_num * blocks[0].self_attn.attn.v_head_dim),
            device=device, dtype=dtype,
        ),
        "attention_output": torch.zeros(
            (layer_count, batch_width,
             blocks[0].self_attn.attn.tp_q_head_num * blocks[0].self_attn.attn.v_head_dim),
            device=device, dtype=dtype,
        ),
        "block_output": torch.zeros(
            (layer_count, batch_width, hidden_size), device=device, dtype=dtype
        ),
    }
    for field in (
        "attention_projection", "post_attention_norm", "pre_feedforward_norm",
        "mlp_output", "post_feedforward_norm",
    ):
        trace[field] = torch.zeros_like(trace["block_input"])
    return trace


def _install_q1_layer_trace_hooks(model):
    """Install graph-capturable copies for recurrent hidden and post-RoPE QKV."""
    handles = []

    def copy_trace(batch, field: str, layer_index: int, value) -> None:
        trace = getattr(batch, "loopahead_layer_trace", None)
        if trace is None or value is None:
            return
        destination = trace[field]
        destination[layer_index, : value.shape[0]].copy_(value.reshape(value.shape[0], -1))

    for layer_index, block in enumerate(model.recurrent_executor.blocks):
        def record_block_input(_module, args, layer_index=layer_index):
            if len(args) >= 3:
                _module._loopahead_trace_batch = args[2]
                # Huginn's four-norm block invokes projections directly rather
                # than LlamaAttention.forward; bind its batch at block entry.
                _module.self_attn.qkv_proj._loopahead_trace_batch = args[2]
                copy_trace(args[2], "block_input", layer_index, args[1])

        def record_block_output(_module, args, output, layer_index=layer_index):
            if len(args) >= 3:
                value = output[0] if isinstance(output, tuple) else output
                copy_trace(args[2], "block_output", layer_index, value)

        def record_attention_input(_module, args, kwargs, layer_index=layer_index):
            batch = kwargs.get("forward_batch", args[2] if len(args) > 2 else None)
            value = kwargs.get("hidden_states", args[1] if len(args) > 1 else None)
            if batch is not None:
                copy_trace(batch, "attention_input", layer_index, value)

        def record_qkv_pre_rope(_module, args, output, layer_index=layer_index):
            batch = getattr(_module, "_loopahead_trace_batch", None)
            if batch is not None:
                value = output[0] if isinstance(output, tuple) else output
                copy_trace(batch, "qkv_pre_rope", layer_index, value)

        def record_qkv(_module, args, layer_index=layer_index):
            if len(args) >= 4:
                batch = args[3]
                copy_trace(batch, "q", layer_index, args[0])
                copy_trace(batch, "k", layer_index, args[1])
                copy_trace(batch, "v", layer_index, args[2])

        def record_attention_output(_module, args, output, layer_index=layer_index):
            if len(args) >= 4:
                copy_trace(args[3], "attention_output", layer_index, output)

        def record_submodule_output(
            _module, args, output, *, layer_index, field, block
        ):
            value = output[0] if isinstance(output, tuple) else output
            copy_trace(
                getattr(block, "_loopahead_trace_batch", None),
                field, layer_index, value,
            )

        handles.append(block.register_forward_pre_hook(record_block_input))
        handles.append(block.register_forward_hook(record_block_output))
        handles.append(block.self_attn.register_forward_pre_hook(
            record_attention_input, with_kwargs=True
        ))
        # The QKV projection module has no ForwardBatch argument. Bind the
        # current batch in the self-attention pre-hook, then consume it here.
        def bind_trace_batch(_module, args, kwargs, layer_index=layer_index):
            batch = kwargs.get("forward_batch", args[2] if len(args) > 2 else None)
            projection = model.recurrent_executor.blocks[layer_index].self_attn.qkv_proj
            projection._loopahead_trace_batch = batch

        handles.append(block.self_attn.register_forward_pre_hook(
            bind_trace_batch, with_kwargs=True
        ))
        handles.append(block.self_attn.qkv_proj.register_forward_hook(record_qkv_pre_rope))
        handles.append(block.self_attn.attn.register_forward_pre_hook(record_qkv))
        handles.append(block.self_attn.attn.register_forward_hook(record_attention_output))
        modules = [(block.self_attn.o_proj, "attention_projection"),
                   (block.mlp, "mlp_output")]
        for names, field in (
            (("norm_1",), "attention_input"),
            (("norm_2", "post_attention_layernorm"), "post_attention_norm"),
            (("norm_3", "pre_feedforward_layernorm"), "pre_feedforward_norm"),
            (("norm_4", "post_feedforward_layernorm"), "post_feedforward_norm"),
        ):
            module = next((getattr(block, name) for name in names if hasattr(block, name)), None)
            if module is not None:
                modules.append((module, field))
        for module, field in modules:
            handles.append(module.register_forward_hook(
                lambda module, args, output, layer_index=layer_index,
                field=field, block=block: record_submodule_output(
                    module, args, output, layer_index=layer_index,
                    field=field, block=block,
                )
            ))
    return handles


class RecurrentCudaGraphRunner(DecodeCudaGraphRunner):
    """Extend SGLang decode graphs with role-specific graph sets.

    SGLang already owns graph inputs for request rows, positions, cache slots,
    and attention metadata. Recurrent and post additionally copy the hidden
    state inputs ordinary causal LMs do not have.
    """

    def capture(self) -> None:
        """Allocate shared banks and capture each configured (role, batch size).

        Called by SGLang's runner initialization/capture lifecycle, not once per
        request. Batch sizes count internal lanes. Role-specific uint8 payloads
        feed shared graph input buffers; persistent state banks let a lane move
        between different batch rows and widths without losing its hidden state.
        Only attention-bearing roles allocate KV slots and update request maps.
        """
        # SGLang exposes graph-owned decode tensors through
        # DecodeInputBuffers.  These aliases keep LoopAhead's graph operations on
        # the exact same physical storage as SGLang's replay registry.
        self.input_ids = self.buffers.input_ids
        self.req_pool_indices = self.buffers.req_pool_indices
        self.seq_lens = self.buffers.seq_lens
        self.out_cache_loc = self.buffers.out_cache_loc
        self.positions = self.buffers.positions
        # Default-off read-only Raven coda experiment. Allocate before ordinary
        # role capture; every graph has independent bounds (including trees).
        from .q1_final_prefix_gpu import Q1FinalPrefixArena
        self.q1_final_prefix = Q1FinalPrefixArena(self)

        original_bs = self.capture_bs
        original_compile_bs = self.compile_bs
        if not original_bs:
            raise ValueError("recurrent CUDA graphs require tree time widths")

        roles = ("recurrent", "pre", "post")
        configured = getattr(
            self.model_runner.server_args, "recurrent_role_batch_sizes", None
        )
        if configured is None:
            raise ValueError("LoopAhead requires role CUDA graph sizes")
        role_batch_sizes = {role: list(configured[role]) for role in roles}
        if any(
            not sizes or not set(sizes) <= set(original_bs)
            for sizes in role_batch_sizes.values()
        ):
            raise ValueError("role CUDA graph sizes exceed configured batch sizes")
        live_lane_capacity = max(max(sizes) for sizes in role_batch_sizes.values())
        tree_nodes = getattr(self.model_runner.server_args, "draft_q1_tree_nodes", 0)
        if tree_nodes:
            # Cached LOOPAHEAD states are persistent lane state too, but do not
            # count as live pipeline lanes. A lane may own its current state
            # plus the unconsumed suffix of one verified tree path. Size the
            # state bank for that worst case instead of incorrectly tying its
            # capacity to CUDA graph batch width. The per-role graph batches
            # remain bounded by live_lane_capacity.
            tree_depth = int(getattr(
                self.model_runner.server_args, "draft_q1_tree_depth", 1
            ))
            if getattr(
                self.model_runner.server_args, "shallow_verify_bonus_tree_cache", False
            ):
                tree_depth += 2
            state_rows_per_lane = max(1, tree_depth)
        else:
            state_rows_per_lane = 1
        self.state_bank_capacity = live_lane_capacity * state_rows_per_lane

        # One CUDA upload destination per exact graph shape, not per request.
        self.recurrent_metadata_banks: dict[tuple[str, int], torch.Tensor] = {}
        self.recurrent_metadata_initialized: set[tuple[str, int]] = set()
        self.mapping_parent_req_pool_indices = torch.zeros_like(self.req_pool_indices)
        self.mapping_copy_lens = torch.full_like(self.seq_lens, -1)
        allocator = self.model_runner.token_to_kv_pool_allocator
        self.decode_slots = DecodeSlotPool(allocator.size, self.req_pool_indices.device)

        # TODO: Move cuda_graph_inputs() and its per-width buffer cache from
        # RecurrentServingModel into this runner; they are graph-owned scratch.
        hidden, injected = self.model_runner.model.cuda_graph_inputs(original_bs[-1])
        # Bank indices are persistent lane-state slots, NOT request-pool rows
        # or KV slot IDs. Tree-cached suffixes can outlive their one live lane,
        # so the bank may be wider than any captured role batch. Per-width
        # model inputs remain separate gather buffers.
        hidden_bank_shape = (self.state_bank_capacity, *hidden.shape[1:])
        self.recurrent_hidden_bank = torch.zeros(
            hidden_bank_shape, dtype=hidden.dtype, device=hidden.device
        )
        self.recurrent_injected_bank = (
            None if injected is None else torch.zeros(
                (self.state_bank_capacity, *injected.shape[1:]),
                dtype=injected.dtype, device=injected.device,
            )
        )
        logger.info(
            "LoopAhead state bank rows=%s live_lane_capacity=%s cached_rows_per_lane=%s",
            self.state_bank_capacity, live_lane_capacity, state_rows_per_lane,
        )
        self.recurrent_token_bank = torch.zeros(
            self.state_bank_capacity,
            dtype=self.input_ids.dtype,
            device=self.input_ids.device,
        )
        self.recurrent_position_bank = torch.zeros(
            self.state_bank_capacity,
            dtype=self.positions.dtype,
            device=self.positions.device,
        )
        self.state_input_slots = torch.full_like(self.seq_lens, -1)
        self.state_output_slots = torch.full_like(self.seq_lens, -1)

        self.q1_layer_trace_enabled = (
            os.environ.get("LOOPAHEAD_Q1_LAYER_TRACE") == "1"
        )
        if self.q1_layer_trace_enabled:
            self.q1_layer_trace_normal = _allocate_q1_layer_trace(
                self.model_runner.model, max(original_bs)
            )
            self.q1_layer_trace_tree: dict[int, dict[str, torch.Tensor]] = {}
            self.q1_layer_trace_block: dict[
                tuple[int, int, bool, bool], dict[str, torch.Tensor]
            ] = {}
            self.q1_layer_trace_handles = _install_q1_layer_trace_hooks(
                self.model_runner.model
            )

        # Opt-in graph-captured attention traces. Hooks execute at capture time
        # and add device-to-device copies to both graph variants, so runtime
        # diagnosis compares outputs from the actual replayed kernels.
        if os.environ.get("LOOPAHEAD_Q1_ATTN_TRACE") == "1":
            layers = self.model_runner.model.attention_layers["recurrent"]
            if layers:
                width = layers[0].tp_q_head_num * layers[0].v_head_dim
                self.q1_attn_normal_trace = torch.zeros(
                    (len(layers), max(original_bs), width),
                    dtype=hidden.dtype, device=hidden.device,
                )
                self.q1_attn_normal_q = torch.zeros(
                    (max(original_bs), width), dtype=hidden.dtype, device=hidden.device,
                )
                self.q1_attn_normal_input = torch.zeros(
                    (max(original_bs), hidden.shape[1]),
                    dtype=hidden.dtype, device=hidden.device,
                )
                self.q1_attn_normal_core_input = torch.zeros_like(
                    self.q1_attn_normal_input
                )
                self.q1_attn_trace_handles = []
                for index, layer in enumerate(layers):
                    def record_attention(_module, args, output, layer_index=index):
                        destination = getattr(args[3], "loopahead_attn_trace", None)
                        if destination is not None:
                            destination[layer_index, :output.shape[0]].copy_(output)
                    self.q1_attn_trace_handles.append(
                        layer.register_forward_hook(record_attention)
                    )
                    if index == 0:
                        def record_q(_module, args):
                            destination = getattr(args[3], "loopahead_q_trace", None)
                            if destination is not None:
                                destination[:args[0].shape[0]].copy_(args[0])
                        self.q1_attn_trace_handles.append(
                            layer.register_forward_pre_hook(record_q)
                        )
                        first_attention = self.model_runner.model.recurrent_executor.blocks[0].self_attn
                        def record_input(_module, args, kwargs):
                            batch = kwargs["forward_batch"]
                            destination = getattr(batch, "loopahead_attn_input_trace", None)
                            if destination is not None:
                                source = kwargs["hidden_states"]
                                destination[:source.shape[0]].copy_(source)
                        self.q1_attn_trace_handles.append(
                            first_attention.register_forward_pre_hook(record_input, with_kwargs=True)
                        )

        roles = ("recurrent", "pre", "post")
        self.recurrent_mapping_roles = frozenset(
            role
            for role in roles
            if self.model_runner.model.attention_layers[role]
        )
        from .causal_group_attention import configure_causal_group_attention
        self.causal_group_attn_backend = configure_causal_group_attention(self)
        # Diagnostic parity mode: make the ordinary one-token recurrent graph
        # use the same extend/TARGET_VERIFY family as the q1 tree and block.
        # Keep its metadata private: decode graphs and speculative graphs have
        # different indptr, mask and KV-index layouts, even at width one.
        self.singleton_verify_attention = (
            os.environ.get("LOOPAHEAD_SINGLETON_VERIFY_ATTENTION") == "1"
        )
        if self.singleton_verify_attention:
            if self.recurrent_mapping_roles != frozenset(("recurrent",)):
                raise ValueError(
                    "singleton verify attention currently requires an attention-only recurrent role"
                )
            attn = copy(self.attn_backend)
            attn.num_draft_tokens = 1
            for name in (
                "kv_indptr", "qo_indptr", "mask_indptr", "cuda_graph_kv_indices",
                "cuda_graph_custom_mask", "cuda_graph_attn_logits", "cuda_graph_attn_lse",
                "cuda_graph_num_kv_splits", "window_kv_indptr",
                "cuda_graph_window_kv_indices", "cuda_graph_window_num_kv_splits",
                "cuda_graph_window_kv_offsets", "cuda_graph_swa_attn_logits",
                "cuda_graph_swa_out_cache_loc",
            ):
                value = getattr(attn, name, None)
                if isinstance(value, torch.Tensor):
                    setattr(attn, name, torch.zeros_like(value))
            # The one query may attend the complete prefix and itself. A
            # pre-filled all-one mask avoids a dynamic per-length mask upload.
            attn.cuda_graph_custom_mask.fill_(1)
            self.singleton_verify_attn_backend = attn

        if not isinstance(self.backend, FullCudaGraphBackend):
            raise ValueError("LoopAhead requires SGLang's full CUDA graph backend")

        self.role_batch_sizes = role_batch_sizes

        def memory_audit(label):
            if os.environ.get('LOOPAHEAD_GRAPH_MEMORY_AUDIT') == '1':
                free, total = torch.cuda.mem_get_info()
                logger.info('LoopAhead graph memory %s allocated=%.3f GiB reserved=%.3f GiB device_used=%.3f GiB',
                    label, torch.cuda.memory_allocated() / 2**30, torch.cuda.memory_reserved() / 2**30,
                    (total - free) / 2**30)

        for role in roles:
            self.capture_role = role
            self.capture_bs = role_batch_sizes[role]
            self.compile_bs = [size for size in original_compile_bs if size in self.capture_bs]
            super().capture()
            memory_audit(role)

        self.capture_role = None
        self.compile_bs = original_compile_bs
        self.capture_bs = original_bs
        self._active_role = roles[0]
        self.recurrent_graph_keys: dict[tuple[str, int, str | None], ShapeKey] = {}
        for role, sizes in role_batch_sizes.items():
            self._active_role = role
            for size in sizes:
                self.recurrent_graph_keys[(role, size, None)] = (self._make_graph_key(size))
        self._active_role = roles[0]

        if os.environ.get("LOOPAHEAD_RAVEN_ORDINARY_CORE_K", "0") == "1":
            from .ordinary_core_k import RavenOrdinaryCoreKGraphs
            self.raven_ordinary_core_k = RavenOrdinaryCoreKGraphs(
                self, causal=os.environ.get("LOOPAHEAD_RAVEN_ORDINARY_CAUSAL_WIDE", "0") == "1",
                carry=os.environ.get("LOOPAHEAD_RAVEN_ORDINARY_K_CARRY", "0") == "1",
            )
            memory_audit('ordinary_core_k')

        if (os.environ.get('LOOPAHEAD_RAVEN_STABLE_WAVEFRONT', 'off') != 'off'
                or os.environ.get('LOOPAHEAD_RAVEN_STABLE_WAVEFRONT_CAPTURE', '0') == '1'):
            from .stable_wavefront import RavenStableWavefrontGraphs
            core = getattr(self, 'raven_ordinary_core_k', None)
            if core is None:
                raise ValueError('stable wavefront capture requires ordinary CORE-K')
            self.raven_stable_wavefront = RavenStableWavefrontGraphs(self, core)

        if os.environ.get("LOOPAHEAD_RAVEN_PRIVATE_DECODE_GRAPHS", "0") == "1":
            from .raven_private_decode import RavenPrivateDecodeGraphs
            self.raven_private_decode = RavenPrivateDecodeGraphs(self)

        tree_nodes = getattr(self.model_runner.server_args, "draft_q1_tree_nodes", 0)
        raven_tree = bool(tree_nodes and self.model_runner.model.spec.family == "raven")
        self.raven_q1_tree_parallel = bool(
            raven_tree and getattr(
                self.model_runner.server_args, "draft_raven_parallel_tree", False
            )
        )
        self.raven_q1_tree_reference = raven_tree and not self.raven_q1_tree_parallel
        # Raven uses ordinary role graphs for the staged reference path; do
        # not capture the Ouro-only one-pass TARGET_VERIFY tree or block graphs.
        if self.raven_q1_tree_reference:
            logger.info(
                "Raven LOOPAHEAD q1-tree staged reference enabled (requested_nodes=%d); "
                "selected path uses ordinary role graphs, siblings are not evaluated",
                tree_nodes,
            )
            tree_nodes = 0
        self.tree_decode_attention = (
            os.environ.get("LOOPAHEAD_TREE_DECODE_ATTENTION") == "1"
        )
        self.q1_block_causal_verify = (
            os.environ.get("LOOPAHEAD_Q1_BLOCK_CAUSAL_GRAPH") == "1"
        )
        if self.q1_block_causal_verify and (
            self.tree_decode_attention
            or os.environ.get("LOOPAHEAD_Q1_BLOCK_FULL_SEQ_LEN") == "1"
        ):
            raise ValueError(
                "causal q1 block verification requires prefix-only TARGET_VERIFY attention"
            )
        if (
            self.tree_decode_attention
            and os.environ.get("LOOPAHEAD_Q1_BLOCK_FULL_SEQ_LEN") == "1"
        ):
            raise ValueError(
                "decode-style LOOPAHEAD attention requires prefix-only block lengths"
            )
        if tree_nodes:
            adaptive = getattr(
                self.model_runner.server_args, "draft_q1_tree_adaptive_budget", False
            )
            tree_widths = capture_tree_widths(tree_nodes,
                os.environ.get('LOOPAHEAD_Q1_TREE_CAPTURE_WIDTHS', ''), adaptive)
            if self.q1_layer_trace_enabled and self.tree_decode_attention:
                # A one-row graph is the ordinary singleton-DECODE reference
                # for each real node, replayed with that node's prefix+ancestors.
                tree_widths = sorted(set((*tree_widths, 1)))
            if self.raven_q1_tree_parallel:
                endpoint = self.model_runner.server_args.recurrent_step_size - 1
                self.raven_q1_role_graphs = {}
                window_cap = int(os.environ.get("LOOPAHEAD_RAVEN_CONTINUOUS_WINDOW_CAPTURE_TOKENS", "0"))
                if os.environ.get("LOOPAHEAD_RAVEN_CONTINUOUS_WINDOW", "off") != "off":
                    window_cap = max(window_cap, int(os.environ.get("LOOPAHEAD_RAVEN_CONTINUOUS_WINDOW_MAX_TOKENS", "8")))
                block_widths = (
                    range(1, min(tree_nodes, max(window_cap, int(getattr(
                        self.model_runner.server_args, "draft_q1_tree_depth", 1
                    )))) + 1)
                    if getattr(self.model_runner.server_args, "shallow_verify_consume", False)
                    else ()
                )
                for width in sorted(set((*tree_widths, *block_widths))):
                    for role, stage in (("pre", 0), ("core", 0), ("post", endpoint)):
                        self._capture_raven_q1_role(role, stage, width)
                self.raven_core_group_graphs = {}
                if os.environ.get("LOOPAHEAD_RAVEN_BLOCK_CORE_GROUP", "0") == "1":
                    for width in block_widths:
                        self._capture_raven_q1_role("core", 0, width,
                                                    iterations=self.model_runner.server_args.recurrent_step_size)
                if (os.environ.get("LOOPAHEAD_Q1_TREE_BONUS_CORE_GROUP", "0") == "1"
                        or os.environ.get("LOOPAHEAD_Q1_TREE_BONUS_CAPTURE_CORE_GROUP", "0") == "1"):
                    if 1 not in tree_widths:
                        raise ValueError("bonus core group requires a width-one q1 capture")
                    steps = self.model_runner.server_args.recurrent_step_size
                    bonus_width = int(os.environ.get('LOOPAHEAD_Q1_TREE_BONUS_CAPTURE_NODES', '1'))
                    for width in tree_widths:
                        if steps > 1 and width <= bonus_width and width not in self.raven_core_group_graphs:
                            self._capture_raven_q1_role("core", 0, width, iterations=steps)
                self.q1_tree_graph_widths = tuple(tree_widths)
                memory_audit('q1_roles')
                self.q1_tree_graph_nodes = tree_nodes
                self._capture_ordinary_patch_graphs()
                if (os.environ.get('LOOPAHEAD_RAVEN_JOINT_Q1_CORE', 'off') != 'off'
                        or os.environ.get('LOOPAHEAD_RAVEN_JOINT_Q1_CAPTURE', '0') == '1'):
                    from .joint_core import RavenJointCoreGraphs
                    self.raven_joint_core = RavenJointCoreGraphs(self)
                    memory_audit('joint_core_and_k')
                if (os.environ.get('LOOPAHEAD_RAVEN_JOINT_Q1_POST', '0') == '1'
                        or os.environ.get('LOOPAHEAD_RAVEN_JOINT_Q1_POST_CAPTURE', '0') == '1'):
                    from .joint_post import RavenJointPostGraphs
                    self.raven_joint_post = RavenJointPostGraphs(self)
                    memory_audit('joint_post')
                return
            self.q1_tree_backend = FullCudaGraphBackend(self)
            self.q1_tree_graphs: dict[int, dict[str, Any]] = {}
            for width in tree_widths:
                self._capture_q1_tree(width)
                self.q1_tree_graphs[width] = {
                    "input_ids": self.q1_tree_input_ids,
                    "positions": self.q1_tree_positions,
                    "req_pool_indices": self.q1_tree_req_pool_indices,
                    "seq_lens": self.q1_tree_seq_lens,
                    "out_cache_loc": self.q1_tree_out_cache_loc,
                    "attn_backend": self.q1_tree_attn_backend,
                    "decode_ancestors": getattr(self.q1_tree_attn_backend, "loopahead_ancestors", None),
                    "decode_ancestor_cumsum": getattr(self.q1_tree_attn_backend, "loopahead_ancestor_cumsum", None),
                    "backend": self.q1_tree_backend,
                    "key": self.q1_tree_graph_key,
                    "batch": self.q1_tree_graph_batch,
                }
            self.q1_tree_graph_widths = tuple(tree_widths)
            # Preserve legacy aliases for metrics and tree selection.
            self.q1_tree_graph_nodes = tree_nodes
            if (os.environ.get('LOOPAHEAD_OURO_JOINT_Q1_CORE', 'off') != 'off'
                    or os.environ.get('LOOPAHEAD_OURO_JOINT_Q1_CAPTURE', '0') == '1'):
                from .ouro_joint_core import OuroJointCoreGraphs
                self.ouro_joint_core = OuroJointCoreGraphs(self)
            if getattr(self.model_runner.server_args, "shallow_verify_consume", False):
                # The continuation must carry the full accepted q1 path so the
                # final TARGET_VERIFY can validate/commit it as one block.
                # Capture exact widths for eligible block lengths so short
                # paths do not execute padded verification rows.
                block_depth = getattr(
                    self.model_runner.server_args, "draft_q1_tree_depth", 3
                )
                block_width = min(tree_nodes, block_depth)
                if block_width < 2:
                    raise ValueError("q1 block consume requires a graph width of at least two")
                min_block_width = getattr(
                    self.model_runner.server_args, "shallow_verify_min_tokens", None
                )
                if min_block_width is None:
                    min_block_width = max(2, block_width - 1)
                min_block_width = min(block_width, max(2, min_block_width))
                self.q1_block_widths = tuple(range(min_block_width, block_width + 1))
                block_stage_plan = Q1BlockStagePlan.for_loops(
                    self.model_runner.server_args.loopahead_stages
                )
                for width in self.q1_block_widths:
                    for stage in (*block_stage_plan.prefix_stages, block_stage_plan.final_stage):
                        self._capture_q1_block_stage(stage, width)
                    if (
                        os.environ.get("LOOPAHEAD_Q1_BLOCK_STAGGERED") == "1"
                        and os.environ.get("LOOPAHEAD_Q1_BLOCK_PARALLEL_TAIL") == "1"
                    ):
                        self._capture_q1_block_stage(
                            block_stage_plan.final_stage,
                            width,
                            tail_replica=True,
                        )
                    # The block root's stage-1 output already exists in the
                    # ordinary lane. Recurrent block verification therefore
                    # needs only suffix rows at its first remaining loop.
                    suffix_stages = (
                        tuple(
                            stage for stage in block_stage_plan.prefix_stages[:-1]
                            if stage >= int(os.environ.get(
                                "LOOPAHEAD_Q1_BLOCK_ROOT_REUSE_START_STAGE", "1"
                            ))
                        )
                        if os.environ.get("LOOPAHEAD_Q1_BLOCK_ROOT_PREFIX_REUSE") == "1"
                        else (1,)
                    )
                    for stage in suffix_stages:
                        self._capture_q1_block_stage(
                            stage, width - 1, suffix=True,
                        )
                if os.environ.get("LOOPAHEAD_Q1_BLOCK_FINAL_PARENT_INCLUSIVE") == "1":
                    # The final-q graph includes one additional parent row.
                    # Every smaller width is already captured by the loop
                    # above; only the largest width needs a new graph.
                    self._capture_q1_block_stage(
                        block_stage_plan.final_stage,
                        self.q1_block_widths[-1] + 1,
                    )
                    if os.environ.get("LOOPAHEAD_Q1_BLOCK_FINAL_PARENT_SPLIT") == "1":
                        # The parent uses a private singleton graph, so its
                        # logits are ready before the block suffix finishes.
                        self._capture_q1_block_stage(
                            block_stage_plan.final_stage, 1,
                        )
            if getattr(self.model_runner.server_args, "draft_q2_tree_prefetch", False):
                self._capture_q2_tree(tree_nodes)

    def _capture_raven_q1_role(self, role: str, stage: int, width: int, *, iterations: int = 1) -> None:
        """Capture one Raven role over all tree nodes and its own KV timeline."""
        source = self.attn_backend
        attn = copy(source)
        for name in (
            "kv_indptr", "qo_indptr", "mask_indptr", "cuda_graph_kv_indices",
            "cuda_graph_custom_mask", "cuda_graph_attn_logits",
            "cuda_graph_attn_lse", "cuda_graph_num_kv_splits",
            "window_kv_indptr", "cuda_graph_window_kv_indices",
            "cuda_graph_window_num_kv_splits", "cuda_graph_window_kv_offsets",
            "cuda_graph_swa_attn_logits", "cuda_graph_swa_out_cache_loc",
        ):
            value = getattr(source, name, None)
            if isinstance(value, torch.Tensor):
                setattr(attn, name, torch.zeros_like(value))
        if (attn.cuda_graph_custom_mask is None
                or attn.cuda_graph_custom_mask.numel() < width * width):
            raise ValueError("Raven tree exceeds SGLang custom-mask capacity")

        device = self.positions.device
        ids = torch.zeros(width, dtype=self.input_ids.dtype, device=device)
        positions = torch.arange(width, dtype=self.positions.dtype, device=device)
        batch_width = width if self.tree_decode_attention else 1
        req_all = torch.zeros((iterations, batch_width), dtype=self.req_pool_indices.dtype, device=device)
        seq_all = torch.zeros((iterations, batch_width), dtype=self.seq_lens.dtype, device=device)
        cache_all = torch.zeros((iterations, width), dtype=self.out_cache_loc.dtype, device=device)
        req_indices, seq_lens, cache_locs = req_all[0], seq_all[0], cache_all[0]
        hidden = torch.zeros(
            (width, *self.recurrent_hidden_bank.shape[1:]),
            dtype=self.recurrent_hidden_bank.dtype, device=device,
        )
        injected = torch.zeros_like(hidden)
        self.model_runner.req_to_token_pool.req_to_token[0, :width].zero_()
        attn.cuda_graph_custom_mask[:width * width].copy_(
            torch.tril(torch.ones((width, width), dtype=torch.uint8, device=device)).flatten()
        )
        if self.tree_decode_attention:
            configure_decode_tree_attention(attn, width, prefix_seed=0,
                page_size=self.model_runner.server_args.page_size, ancestry_from_mask=True)
        batch = ForwardBatch(
            forward_mode=ForwardMode.DECODE if self.tree_decode_attention else ForwardMode.TARGET_VERIFY,
            batch_size=batch_width,
            input_ids=ids,
            req_pool_indices=req_indices,
            seq_lens=seq_lens,
            out_cache_loc=cache_locs,
            seq_lens_sum=width,
            seq_lens_cpu=torch.full((batch_width,), width, dtype=torch.int32),
            positions=positions,
            spec_info=None if self.tree_decode_attention else SimpleNamespace(
                custom_mask=attn.cuda_graph_custom_mask[:0],
                draft_token_num=width,
            ),
            spec_algorithm=SpeculativeAlgorithm.NONE,
            capture_hidden_mode=CaptureHiddenMode.NULL,
        )
        batch.loopahead_all_logits = True
        batches = [batch]
        for offset in range(1, iterations):
            later = copy(batch)
            later.req_pool_indices, later.seq_lens, later.out_cache_loc = req_all[offset], seq_all[offset], cache_all[offset]
            batches.append(later)
        backend = FullCudaGraphBackend(self)
        model = self.model_runner.model
        previous_draft_tokens = attn.num_draft_tokens
        attn.num_draft_tokens = width
        self._active_role = f"raven_q1_{role}_{stage}_{width}"
        if iterations > 1:
            self._active_role += f"_k{iterations}"
        key = ShapeKey(size=width, variant_label=self._active_role)
        prefix_arena = self.q1_final_prefix
        prefix_limits = (prefix_arena.control(('tree', width), width)
                         if role == 'post' and prefix_arena.captured else None)

        def run_once():
            with forward_context(ForwardContext(attn_backend=attn)):
                attn.init_forward_metadata_out_graph(batch)
                if prefix_limits is not None:
                    prefix_arena.apply(attn, prefix_limits)
                if role == "pre":
                    state = model.pre_executor(ids, positions, batch)
                    return state.hidden, state.injected
                state = RecurrentState(
                    hidden=hidden, injected=injected, positions=positions,
                )
                if role == "core":
                    state = model.recurrent_executor(state, batch)
                    for later in batches[1:]:
                        attn.init_forward_metadata_out_graph(later)
                        state = model.recurrent_executor(state, later)
                    return state.hidden, state.injected
                if role == "post":
                    return model.post_executor(state, ids, batch).next_token_logits
                raise ValueError(f"unknown Raven tree role {role}")

        try:
            with graph_capture() as capture_context:
                with backend.capture_session(capture_context.stream):
                    with forward_context(ForwardContext(attn_backend=attn)):
                        attn.init_forward_metadata_out_graph(batch, in_capture=True)
                    backend.capture_one(key, run_once)
        finally:
            attn.num_draft_tokens = previous_draft_tokens
            self._active_role = "recurrent"
        result = (
            backend, key, batch, attn, ids, positions, req_indices,
            seq_lens, cache_locs, hidden, injected,
        )
        if iterations > 1:
            self.raven_core_group_graphs[width] = (result, req_all, seq_all, cache_all, iterations)
        else:
            self.raven_q1_role_graphs[(role, stage, width)] = result

    def execute_raven_core_group(self, width, ids, items, hidden, injected):
        """K ordinary Raven core applications in one private causal graph."""
        result, requests, lengths, caches, iterations = self.raven_core_group_graphs[width]
        if len(items) != iterations or any(item[1] != items[0][1] for item in items):
            raise ValueError("Raven core group requires K equal causal prefixes")
        backend, key, batch, attn, graph_ids, positions, _, _, _, graph_hidden, graph_injected = result
        graph_ids.copy_(ids)
        positions.copy_(items[0][3])
        attn.cuda_graph_custom_mask[:items[0][4].numel()].copy_(items[0][4])
        if self.tree_decode_attention:
            attn.loopahead_prefix_length.fill_(items[0][1])
        for offset, item in enumerate(items):
            shadow, prefix, reserved, _, _, cache_locs, _ = item
            if len(reserved) != width:
                raise ValueError("Raven core group has inconsistent width")
            requests[offset].fill_(shadow.req_pool_idx)
            lengths[offset].fill_(prefix)
        caches.copy_(torch.stack([item[5] for item in items]))
        graph_hidden.copy_(hidden)
        graph_injected.copy_(injected)
        return backend.replay(key, batch)

    def execute_raven_q1_role(
        self, role: str, stage: int, width: int,
        ids: torch.Tensor, positions: torch.Tensor, mask: torch.Tensor,
        req_pool_idx: int, prefix_len: int, cache_locs: torch.Tensor,
        hidden: torch.Tensor | None = None,
        injected: torch.Tensor | None = None,
        *, q1_final_prefix_limits=None,
    ):
        """Replay one batched role without sharing mapping or attention buffers."""
        graph_stage = (0 if role == "core" else
                       self.model_runner.server_args.recurrent_step_size - 1
                       if role == "post" else stage)
        (backend, key, batch, attn, graph_ids, graph_positions,
         req_indices, seq_lens, graph_cache, graph_hidden,
         graph_injected) = self.raven_q1_role_graphs[(role, graph_stage, width)]
        if (ids.numel() != width or cache_locs.numel() != width
                or mask.numel() != width * (prefix_len + width)):
            raise ValueError("Raven tree role metadata has wrong width")
        if mask.numel() > attn.cuda_graph_custom_mask.numel():
            raise ValueError("Raven tree role mask exceeds captured storage")
        graph_ids.copy_(ids)
        graph_positions.copy_(positions)
        req_indices.fill_(req_pool_idx)
        seq_lens.fill_(prefix_len)
        graph_cache.copy_(cache_locs)
        attn.cuda_graph_custom_mask[:mask.numel()].copy_(mask)
        if self.tree_decode_attention:
            attn.loopahead_prefix_length.fill_(prefix_len)
        if role != "pre":
            if hidden is None or injected is None:
                raise ValueError("Raven recurrent/post tree role needs both states")
            graph_hidden.copy_(hidden)
            graph_injected.copy_(injected)
        arena = getattr(self, 'q1_final_prefix', None)
        if role == 'post' and arena is not None and arena.captured:
            control = arena.controls[('tree', width)]
            if q1_final_prefix_limits is None:
                # Other uses of the post graph (q2/final/block diagnostics)
                # must never inherit the preceding q1 tree's read overlay.
                control.zero_()
            elif isinstance(q1_final_prefix_limits, torch.Tensor):
                control.copy_(q1_final_prefix_limits)
            else:
                control.fill_(int(q1_final_prefix_limits))
        return backend.replay(key, batch)

    def _capture_q1_tree(self, node_count: int) -> None:
        """Capture one fixed-node q1 TARGET_VERIFY graph alongside role graphs.

        Capture with private input/attention buffers and a separate graph pool.
        This permits replay on a second stream alongside the normal role graphs;
        request mappings and physical KV remain shared but use distinct rows
        and slots reserved by RecurrentRequest.
        """
        # The ordinary role graphs are sized by live pipeline rows (20 here),
        # while a tree graph has one request and potentially more query nodes.
        # It therefore needs independent token/cache buffers for widths such as
        # 32; slicing the role buffers silently caps the tree at max_rows.
        if node_count > self.model_runner.req_to_token_pool.req_to_token.shape[1]:
            raise ValueError("q1 tree exceeds SGLang request mapping capacity")
        if self.model_runner.model.attention_layers["pre"] or self.model_runner.model.attention_layers["post"]:
            raise ValueError(
                "q1 tree graph capture does not yet support attention-bearing "
                "pre/post roles (Raven requires separate causal tree KV timelines)"
            )
        attn = self.attn_backend
        if attn.cuda_graph_custom_mask is None:
            raise ValueError("q1 tree graph requires SGLang custom-mask storage")
        if attn.cuda_graph_custom_mask.numel() < node_count * node_count:
            raise ValueError("q1 tree exceeds SGLang custom-mask capacity")
        self.q1_tree_input_ids = torch.zeros(
            node_count, dtype=self.input_ids.dtype, device=self.input_ids.device
        )
        self.q1_tree_positions = torch.arange(
            node_count, dtype=self.positions.dtype, device=self.positions.device
        )
        self.q1_tree_req_pool_indices = torch.zeros(
            node_count if self.tree_decode_attention else 1,
            dtype=self.req_pool_indices.dtype, device=self.req_pool_indices.device,
        )
        # TARGET_VERIFY treats seq_lens as the existing prefix. Its draft
        # queries/keys are appended by the attention kernel itself; counting
        # them here exposes the tree nodes twice as prefix KV.
        self.q1_tree_seq_lens = torch.zeros(
            node_count if self.tree_decode_attention else 1,
            dtype=self.seq_lens.dtype, device=self.seq_lens.device,
        )
        self.q1_tree_out_cache_loc = torch.zeros(
            node_count, dtype=self.out_cache_loc.dtype, device=self.out_cache_loc.device
        )
        self.q1_tree_attn_backend = copy(attn)
        for name in (
            "kv_indptr", "qo_indptr", "mask_indptr", "cuda_graph_kv_indices",
            "cuda_graph_custom_mask", "cuda_graph_attn_logits", "cuda_graph_attn_lse",
            "cuda_graph_num_kv_splits", "window_kv_indptr",
            "cuda_graph_window_kv_indices", "cuda_graph_window_num_kv_splits",
            "cuda_graph_window_kv_offsets", "cuda_graph_swa_attn_logits",
            "cuda_graph_swa_out_cache_loc",
        ):
            value = getattr(attn, name, None)
            if isinstance(value, torch.Tensor):
                # TARGET_VERIFY reads indptr[0] as the KV/mask write base.
                # A private graph must not inherit allocator garbage there.
                setattr(self.q1_tree_attn_backend, name, torch.zeros_like(value))
        tree_attn = self.q1_tree_attn_backend
        if self.tree_decode_attention:
            configure_decode_tree_attention(
                tree_attn, node_count, prefix_seed=1,
                page_size=self.model_runner.server_args.page_size,
            )
        self.model_runner.req_to_token_pool.req_to_token[0, :node_count].zero_()
        tree_attn.cuda_graph_custom_mask[: node_count * node_count].copy_(
            torch.tril(torch.ones((node_count, node_count), dtype=torch.uint8, device=self.positions.device)).flatten()
        )
        batch = ForwardBatch(
            forward_mode=(ForwardMode.DECODE if self.tree_decode_attention else ForwardMode.TARGET_VERIFY),
            batch_size=(node_count if self.tree_decode_attention else 1),
            input_ids=self.q1_tree_input_ids,
            req_pool_indices=self.q1_tree_req_pool_indices,
            seq_lens=self.q1_tree_seq_lens,
            out_cache_loc=self.q1_tree_out_cache_loc,
            seq_lens_sum=node_count,
            seq_lens_cpu=torch.tensor([node_count], dtype=torch.int32),
            positions=self.q1_tree_positions,
            spec_info=None if self.tree_decode_attention else SimpleNamespace(
                custom_mask=tree_attn.cuda_graph_custom_mask[:0],
                draft_token_num=node_count,
            ),
            spec_algorithm=SpeculativeAlgorithm.NONE,
            capture_hidden_mode=CaptureHiddenMode.NULL,
        )
        batch.loopahead_all_logits = True
        if self.q1_layer_trace_enabled:
            self.q1_layer_trace_tree[node_count] = _allocate_q1_layer_trace(
                self.model_runner.model, node_count
            )
            batch.loopahead_layer_trace = self.q1_layer_trace_tree[node_count]
        model = self.model_runner.model
        prior_draft_tokens = tree_attn.num_draft_tokens
        tree_attn.num_draft_tokens = node_count
        self._active_role = "q1_tree"
        # The tree's target rows, unlike its SGLang request batch, vary across
        # adaptive captures. Use that exact width as a distinct backend key.
        key = ShapeKey(size=node_count, variant_label="q1_tree")
        profile_tree_phases = (
            os.environ.get("LOOPAHEAD_Q1_TREE_PHASE_PROFILE") == "1"
        )
        phase_events = (
            tuple(torch.cuda.Event(enable_timing=True, external=True) for _ in range(4))
            if profile_tree_phases else None
        )

        def run_once() -> tuple[torch.Tensor, torch.Tensor]:
            with forward_context(ForwardContext(attn_backend=tree_attn)):
                # Triton target-verify has no in-graph hook: its out-graph
                # method must itself be recorded, just as the recurrent role
                # graph does after updating a request mapping. Otherwise KV
                # indices stay frozen at capture's dummy request row.
                tree_attn.init_forward_metadata_out_graph(batch)
                if phase_events is not None:
                    phase_events[0].record()
                state = model.pre_executor(batch.input_ids, batch.positions, batch)
                if phase_events is not None:
                    phase_events[1].record()
                state = model.recurrent_executor(state, batch)
                if phase_events is not None:
                    phase_events[2].record()
                logits = model.post_executor(state, batch.input_ids, batch).next_token_logits
                if phase_events is not None:
                    phase_events[3].record()
                return state.hidden, logits

        try:
            with graph_capture() as capture_context:
                with self.q1_tree_backend.capture_session(capture_context.stream):
                    with forward_context(ForwardContext(attn_backend=tree_attn)):
                        tree_attn.init_forward_metadata_out_graph(batch, in_capture=True)
                    self.q1_tree_backend.capture_one(key, run_once)
        finally:
            tree_attn.num_draft_tokens = prior_draft_tokens
            self._active_role = "recurrent"
        self.q1_tree_graph_key = key
        self.q1_tree_graph_batch = batch
        self.q1_tree_graph_nodes = node_count
        if phase_events is not None:
            profile_events = getattr(self, "q1_tree_profile_events", None)
            if profile_events is None:
                self.q1_tree_profile_events = profile_events = {}
            profile_events[node_count] = phase_events

    def q1_tree_graph_width(self, required_nodes: int) -> int:
        """Return the smallest captured target-row graph covering this tree."""
        widths = getattr(self, "q1_tree_graph_widths", ())
        if not widths:
            raise RuntimeError("q1 tree graph widths were not captured")
        for width in widths:
            if width >= required_nodes:
                return width
        raise ValueError(
            f"q1 tree needs {required_nodes} nodes, captured widths are {widths}"
        )

    def execute_q1_tree(
        self,
        ids: torch.Tensor,
        positions: torch.Tensor,
        custom_mask: torch.Tensor,
        req_pool_idx: int,
        prefix_len: int,
        cache_locs: torch.Tensor,
        decode_ancestors: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Upload q1 tree inputs with TARGET_VERIFY's prefix-only length."""
        node_count = ids.numel()
        capture = getattr(self, "q1_tree_graphs", {}).get(node_count)
        if capture is None:
            if node_count != self.q1_tree_graph_nodes:
                raise ValueError(f"no q1 tree graph captured for width {node_count}")
            capture = {
                "input_ids": self.q1_tree_input_ids,
                "positions": self.q1_tree_positions,
                "req_pool_indices": self.q1_tree_req_pool_indices,
                "seq_lens": self.q1_tree_seq_lens,
                "out_cache_loc": self.q1_tree_out_cache_loc,
                "attn_backend": self.q1_tree_attn_backend,
                "decode_ancestors": getattr(self.q1_tree_attn_backend, "loopahead_ancestors", None),
                "decode_ancestor_cumsum": getattr(self.q1_tree_attn_backend, "loopahead_ancestor_cumsum", None),
                "backend": self.q1_tree_backend,
                "key": self.q1_tree_graph_key,
                "batch": self.q1_tree_graph_batch,
            }
        if ids.numel() != node_count or cache_locs.numel() != node_count:
            raise ValueError("q1 tree must match captured node count")
        if not self.tree_decode_attention:
            if custom_mask.numel() != node_count * (prefix_len + node_count):
                raise ValueError("q1 tree attention mask must cover prefix plus draft nodes")
            if custom_mask.numel() > capture["attn_backend"].cuda_graph_custom_mask.numel():
                raise ValueError("q1 tree attention mask exceeds captured SGLang storage")
        capture["input_ids"].copy_(ids)
        capture["positions"].copy_(positions)
        capture["req_pool_indices"].fill_(req_pool_idx)
        if not self.tree_decode_attention:
            capture["seq_lens"].fill_(prefix_len)
        capture["out_cache_loc"].copy_(cache_locs)
        if self.tree_decode_attention:
            if decode_ancestors is None:
                raise ValueError("decode-style q1 tree requires per-node ancestors")
            ancestors, cumulative = decode_ancestors
            if ancestors.shape != (node_count, node_count) or cumulative.shape != (node_count + 1,):
                raise ValueError("q1 tree decode ancestry has wrong shape")
            capture["attn_backend"].loopahead_prefix_length.fill_(prefix_len)
            capture["decode_ancestors"].copy_(ancestors)
            capture["decode_ancestor_cumsum"].copy_(cumulative)
        else:
            capture["attn_backend"].cuda_graph_custom_mask[: custom_mask.numel()].copy_(custom_mask)
        return capture["backend"].replay(capture["key"], capture["batch"])

    def _capture_q1_block_stage(
        self, stage: int, width: int, *, suffix: bool = False,
        tail_replica: bool = False,
    ) -> None:
        """Capture one causal continuation of an accepted q1 path."""
        if tail_replica and (suffix or stage != self.model_runner.server_args.loopahead_stages - 1):
            raise ValueError("a parallel q1 block replica is only valid for the final stage")
        logger.info(
            "Capturing q1 block stage=%s width=%s tail_replica=%s",
            stage, width, tail_replica,
        )
        attn = copy(self.attn_backend)
        for name in (
            "kv_indptr", "qo_indptr", "mask_indptr", "cuda_graph_kv_indices",
            "cuda_graph_custom_mask", "cuda_graph_attn_logits", "cuda_graph_attn_lse",
            "cuda_graph_num_kv_splits", "window_kv_indptr",
            "cuda_graph_window_kv_indices", "cuda_graph_window_num_kv_splits",
            "cuda_graph_window_kv_offsets", "cuda_graph_swa_attn_logits",
            "cuda_graph_swa_out_cache_loc",
        ):
            value = getattr(attn, name, None)
            if isinstance(value, torch.Tensor):
                # The KV-index builder reads indptr[0] as its write offset.
                # Unlike the backend's original buffers, an empty_like clone
                # leaves that base offset uninitialized during graph replay.
                setattr(attn, name, torch.zeros_like(value))
        if self.tree_decode_attention:
            configure_decode_tree_attention(
                attn, width, prefix_seed=width,
                page_size=self.model_runner.server_args.page_size,
            )
        hidden = torch.zeros(
            (width, self.recurrent_hidden_bank.shape[1]),
            dtype=self.recurrent_hidden_bank.dtype,
            device=self.recurrent_hidden_bank.device,
        )
        positions = torch.arange(width, dtype=self.positions.dtype, device=self.positions.device)
        req_indices = torch.zeros(
            width if self.tree_decode_attention else 1,
            dtype=self.req_pool_indices.dtype, device=self.req_pool_indices.device,
        )
        # Seed capture with a nonempty, valid dummy prefix. The graph replay
        # overwrites this with the selected parent's true prefix length.
        seq_lens = torch.full(
            (width if self.tree_decode_attention else 1,), width,
            dtype=self.seq_lens.dtype, device=self.seq_lens.device,
        )
        cache_locs = torch.zeros(width, dtype=self.out_cache_loc.dtype, device=self.out_cache_loc.device)
        input_ids = torch.zeros(width, dtype=self.input_ids.dtype, device=self.input_ids.device)
        backend = FullCudaGraphBackend(self)
        if stage == 1 and not suffix and hasattr(self, "q1_attn_normal_trace"):
            self.q1_attn_block_trace = torch.zeros(
                (self.q1_attn_normal_trace.shape[0], width,
                 self.q1_attn_normal_trace.shape[2]),
                dtype=self.q1_attn_normal_trace.dtype,
                device=self.q1_attn_normal_trace.device,
            )
            self.q1_attn_block_q = torch.zeros(
                (width, self.q1_attn_normal_q.shape[1]),
                dtype=self.q1_attn_normal_q.dtype,
                device=self.q1_attn_normal_q.device,
            )
            self.q1_attn_block_input = torch.zeros(
                (width, self.q1_attn_normal_input.shape[1]),
                dtype=self.q1_attn_normal_input.dtype,
                device=self.q1_attn_normal_input.device,
            )
            self.q1_attn_block_core_input = torch.zeros_like(
                self.q1_attn_block_input
            )
        self.model_runner.req_to_token_pool.req_to_token[0, :width].zero_()
        if not self.q1_block_causal_verify:
            seed_mask = torch.tril(torch.ones(
                (width, width), dtype=torch.uint8, device=self.positions.device
            ))
            attn.cuda_graph_custom_mask[: seed_mask.numel()].copy_(seed_mask.flatten())
        batch = ForwardBatch(
            forward_mode=(ForwardMode.DECODE if self.tree_decode_attention else ForwardMode.TARGET_VERIFY),
            batch_size=(width if self.tree_decode_attention else 1),
            input_ids=input_ids,
            req_pool_indices=req_indices,
            seq_lens=seq_lens,
            out_cache_loc=cache_locs,
            seq_lens_sum=width,
            seq_lens_cpu=torch.tensor([width], dtype=torch.int32),
            positions=positions,
            spec_info=None if self.tree_decode_attention else SimpleNamespace(
                custom_mask=(
                    None if self.q1_block_causal_verify
                    else attn.cuda_graph_custom_mask[:0]
                ),
                draft_token_num=width,
            ),
            spec_algorithm=SpeculativeAlgorithm.NONE,
            capture_hidden_mode=CaptureHiddenMode.NULL,
        )
        batch.loopahead_all_logits = True
        if self.q1_layer_trace_enabled:
            trace_key = (stage, width, suffix, tail_replica)
            trace = _allocate_q1_layer_trace(self.model_runner.model, width)
            self.q1_layer_trace_block[trace_key] = trace
            batch.loopahead_layer_trace = trace
        if stage == 1 and not suffix and hasattr(self, "q1_attn_block_trace"):
            batch.loopahead_attn_trace = self.q1_attn_block_trace
            batch.loopahead_q_trace = self.q1_attn_block_q
            batch.loopahead_attn_input_trace = self.q1_attn_block_input
        model = self.model_runner.model
        q2_prefix_diag = os.environ.get("LOOPAHEAD_Q1_BLOCK_PREFIX_DIAG") == "1"
        old_draft_tokens = attn.num_draft_tokens
        attn.num_draft_tokens = width
        self._active_role = (
            f"q1_block_{stage}{'_tail' if tail_replica else ''}"
            f"{'_suffix' if suffix else ''}"
        )
        key = self._make_graph_key(1)

        def run_once():
            with forward_context(ForwardContext(attn_backend=attn)):
                attn.init_forward_metadata_out_graph(batch)
                if stage == 1 and not suffix and hasattr(self, "q1_attn_block_core_input"):
                    self.q1_attn_block_core_input.copy_(hidden)
                state = RecurrentState(hidden=hidden, positions=batch.positions)
                state = model.recurrent_executor(state, batch)
                logits = None
                if (
                    stage == self.model_runner.server_args.loopahead_stages - 1
                    or (stage == 1 and suffix and q2_prefix_diag)
                ):
                    logits = model.post_executor(
                        state, batch.input_ids, batch
                    ).next_token_logits
                return state.hidden, logits

        try:
            with graph_capture() as capture_context:
                with backend.capture_session(capture_context.stream):
                    with forward_context(ForwardContext(attn_backend=attn)):
                        attn.init_forward_metadata_out_graph(batch, in_capture=True)
                    backend.capture_one(key, run_once)
        finally:
            attn.num_draft_tokens = old_draft_tokens
            self._active_role = "recurrent"
        captured = (
            backend, key, batch, attn, hidden, positions,
            req_indices, seq_lens, cache_locs,
        )
        if not hasattr(self, "q1_block_stages"):
            self.q1_block_stages = {}
            self.q1_block_stage_variants = {}
            self.q1_block_tail_stage_variants = {}
        if tail_replica:
            self.q1_block_tail_stage_variants[(stage, width, suffix)] = captured
        else:
            self.q1_block_stage_variants[(stage, width, suffix)] = captured
        if suffix and not tail_replica:
            current = getattr(self, "q1_block_stage1_suffix", None)
            if current is None or width > current[4].shape[0]:
                self.q1_block_stage1_suffix = captured
        else:
            current = self.q1_block_stages.get(stage)
            if current is None or width > current[4].shape[0]:
                self.q1_block_stages[stage] = captured

    def q1_block_stage_capture(
        self, stage: int, width: int, *, suffix: bool = False,
        tail_replica: bool = False,
    ) -> tuple[Any, ...]:
        """Get an exact-width captured block graph, falling back to legacy width."""
        if tail_replica:
            capture = getattr(self, "q1_block_tail_stage_variants", {}).get(
                (stage, width, suffix)
            )
            if capture is None:
                raise ValueError(
                    f"parallel q1 block tail stage {stage} width {width} was not captured"
                )
            return capture
        capture = getattr(self, "q1_block_stage_variants", {}).get(
            (stage, width, suffix)
        )
        if capture is not None:
            return capture
        if suffix:
            capture = getattr(self, "q1_block_stage1_suffix", None)
            if capture is not None and capture[4].shape[0] == width:
                return capture
            raise ValueError(f"q1 block suffix width {width} was not captured")
        capture = self.q1_block_stages.get(stage)
        if capture is not None and capture[4].shape[0] == width:
            return capture
        raise ValueError(f"q1 block stage {stage} width {width} was not captured")

    def execute_q1_block_stage(
        self,
        stage: int,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        custom_mask: torch.Tensor,
        req_pool_idx: int,
        prefix_len: int,
        cache_locs: torch.Tensor,
        *,
        suffix: bool = False,
        tail_replica: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Replay one accepted-path continuation with causal tree attention."""
        capture = self.q1_block_stage_capture(
            stage, hidden.shape[0], suffix=suffix,
            tail_replica=tail_replica,
        )
        (backend, key, batch, attn, graph_hidden, graph_positions,
         req_indices, seq_lens, graph_cache_locs) = capture
        width = graph_hidden.shape[0]
        if hidden.shape != graph_hidden.shape or cache_locs.numel() != width:
            raise ValueError("q1 block must match captured width")
        if (
            not self.tree_decode_attention
            and not self.q1_block_causal_verify
            and custom_mask.numel() != width * (prefix_len + width)
        ):
            raise ValueError("q1 block attention mask has wrong size")
        if self.q1_block_causal_verify and custom_mask.numel():
            raise ValueError("causal q1 block graph must not receive a tree mask")
        graph_hidden.copy_(hidden)
        graph_positions.copy_(positions)
        req_indices.fill_(req_pool_idx)
        if self.tree_decode_attention:
            attn.loopahead_prefix_length.fill_(prefix_len)
        else:
            seq_lens.fill_(prefix_len)
        graph_cache_locs.copy_(cache_locs)
        # The custom mask includes the entire prefix and the causal block.
        # Its indptr base must be zero in the private attention backend.
        if not self.tree_decode_attention and not self.q1_block_causal_verify:
            attn.cuda_graph_custom_mask[: custom_mask.numel()].copy_(custom_mask)
        if stage == 1 and os.environ.get("LOOPAHEAD_Q1_BLOCK_EAGER_STAGE1") == "1":
            previous_draft_tokens = attn.num_draft_tokens
            attn.num_draft_tokens = width
            try:
                with forward_context(ForwardContext(attn_backend=attn)):
                    attn.init_forward_metadata_out_graph(batch)
                    state = RecurrentState(hidden=graph_hidden, positions=batch.positions)
                    state = self.model_runner.model.recurrent_executor(state, batch)
                    return state.hidden, None
            finally:
                attn.num_draft_tokens = previous_draft_tokens
        return backend.replay(key, batch)

    def _capture_q2_tree(self, node_count: int) -> None:
        """Capture q2 recurrence on q1-verified hidden rows with tree attention.

        This graph deliberately does not grow a second tree. It processes the
        same selected q1 path using the independent core-1 KV timeline.
        """
        attn = self.attn_backend
        self.q2_tree_hidden_input = torch.zeros(
            (node_count, self.recurrent_hidden_bank.shape[1]),
            dtype=self.recurrent_hidden_bank.dtype,
            device=self.recurrent_hidden_bank.device,
        )
        self.q2_tree_input_ids = torch.zeros(
            node_count, dtype=self.input_ids.dtype, device=self.input_ids.device
        )
        self.q2_tree_positions = torch.arange(
            node_count, dtype=self.positions.dtype, device=self.positions.device
        )
        self.q2_tree_req_pool_indices = torch.zeros(
            node_count if self.tree_decode_attention else 1,
            dtype=self.req_pool_indices.dtype, device=self.req_pool_indices.device,
        )
        self.q2_tree_seq_lens = torch.full(
            (node_count if self.tree_decode_attention else 1,), node_count,
            dtype=self.seq_lens.dtype, device=self.seq_lens.device,
        )
        self.q2_tree_out_cache_loc = torch.zeros(
            node_count, dtype=self.out_cache_loc.dtype, device=self.out_cache_loc.device,
        )
        self.q2_tree_attn_backend = copy(attn)
        for name in (
            "kv_indptr", "qo_indptr", "mask_indptr", "cuda_graph_kv_indices",
            "cuda_graph_custom_mask", "cuda_graph_attn_logits", "cuda_graph_attn_lse",
            "cuda_graph_num_kv_splits", "window_kv_indptr",
            "cuda_graph_window_kv_indices", "cuda_graph_window_num_kv_splits",
            "cuda_graph_window_kv_offsets", "cuda_graph_swa_attn_logits",
            "cuda_graph_swa_out_cache_loc",
        ):
            value = getattr(attn, name, None)
            if isinstance(value, torch.Tensor):
                setattr(self.q2_tree_attn_backend, name, torch.zeros_like(value))
        tree_attn = self.q2_tree_attn_backend
        if self.tree_decode_attention:
            configure_decode_tree_attention(
                tree_attn, node_count, prefix_seed=node_count,
                page_size=self.model_runner.server_args.page_size,
            )
        self.q2_tree_backend = FullCudaGraphBackend(self)
        self.model_runner.req_to_token_pool.req_to_token[0, :node_count].zero_()
        tree_attn.cuda_graph_custom_mask[: node_count * node_count].copy_(
            torch.tril(torch.ones(
                (node_count, node_count), dtype=torch.uint8,
                device=self.positions.device,
            )).flatten()
        )
        batch = ForwardBatch(
            forward_mode=(ForwardMode.DECODE if self.tree_decode_attention else ForwardMode.TARGET_VERIFY),
            batch_size=(node_count if self.tree_decode_attention else 1),
            input_ids=self.q2_tree_input_ids,
            req_pool_indices=self.q2_tree_req_pool_indices,
            seq_lens=self.q2_tree_seq_lens,
            out_cache_loc=self.q2_tree_out_cache_loc,
            seq_lens_sum=node_count,
            seq_lens_cpu=torch.tensor([node_count], dtype=torch.int32),
            positions=self.q2_tree_positions,
            spec_info=None if self.tree_decode_attention else SimpleNamespace(
                custom_mask=tree_attn.cuda_graph_custom_mask[:0],
                draft_token_num=node_count,
            ),
            spec_algorithm=SpeculativeAlgorithm.NONE,
            capture_hidden_mode=CaptureHiddenMode.NULL,
        )
        batch.loopahead_all_logits = True
        model = self.model_runner.model
        prior_draft_tokens = tree_attn.num_draft_tokens
        tree_attn.num_draft_tokens = node_count
        self._active_role = "q2_tree"
        key = self._make_graph_key(1)

        def run_once() -> tuple[torch.Tensor, torch.Tensor]:
            with forward_context(ForwardContext(attn_backend=tree_attn)):
                tree_attn.init_forward_metadata_out_graph(batch)
                state = RecurrentState(
                    hidden=self.q2_tree_hidden_input, positions=batch.positions
                )
                state = model.recurrent_executor(state, batch)
                logits = model.post_executor(
                    state, batch.input_ids, batch
                ).next_token_logits
                return state.hidden, logits

        try:
            with graph_capture() as capture_context:
                with self.q2_tree_backend.capture_session(capture_context.stream):
                    with forward_context(ForwardContext(attn_backend=tree_attn)):
                        tree_attn.init_forward_metadata_out_graph(batch, in_capture=True)
                    self.q2_tree_backend.capture_one(key, run_once)
        finally:
            tree_attn.num_draft_tokens = prior_draft_tokens
            self._active_role = "recurrent"
        self.q2_tree_graph_key = key
        self.q2_tree_graph_batch = batch
        self.q2_tree_graph_nodes = node_count

    def execute_q2_tree(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        custom_mask: torch.Tensor,
        req_pool_idx: int,
        seq_len: int,
        cache_locs: torch.Tensor,
        decode_ancestors: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Replay the captured q2 tree on the accepted q1 path."""
        node_count = self.q2_tree_graph_nodes
        if hidden.shape != self.q2_tree_hidden_input.shape or cache_locs.numel() != node_count:
            raise ValueError("q2 tree must match captured node count")
        self.q2_tree_hidden_input.copy_(hidden)
        self.q2_tree_positions.copy_(positions)
        self.q2_tree_req_pool_indices.fill_(req_pool_idx)
        if self.tree_decode_attention:
            if decode_ancestors is None:
                raise ValueError("decode-style q2 path requires per-node ancestors")
            ancestors, cumulative = decode_ancestors
            if ancestors.shape != (node_count, node_count) or cumulative.shape != (node_count + 1,):
                raise ValueError("q2 decode ancestry has wrong shape")
            self.q2_tree_attn_backend.loopahead_prefix_length.fill_(seq_len)
            self.q2_tree_attn_backend.loopahead_ancestors.copy_(ancestors)
            self.q2_tree_attn_backend.loopahead_ancestor_cumsum.copy_(cumulative)
        else:
            self.q2_tree_seq_lens.fill_(seq_len)
        self.q2_tree_out_cache_loc.copy_(cache_locs)
        if not self.tree_decode_attention:
            self.q2_tree_attn_backend.cuda_graph_custom_mask[: custom_mask.numel()].copy_(custom_mask)
        return self.q2_tree_backend.replay(self.q2_tree_graph_key, self.q2_tree_graph_batch)

    def _make_graph_key(
        self,
        size: int,
        stream_idx: int | None = None,
        variant_label: str | None = None,
    ) -> ShapeKey:
        """Return SGLang's shape key with the current role in its variant label.

        size is the exact lane count; stream_idx and variant_label preserve the
        upstream key interface. Capture uses capture_role; replay uses
        _active_role. Thus pre/core/post graphs of the same width never collide.
        """
        role = getattr(self, "capture_role", None) or getattr(self, "_active_role", None)
        if role is not None:
            variant_label = (role if variant_label is None else f"{role}:{variant_label}")
        return super()._make_graph_key(size, stream_idx, variant_label)

    def capture_prepare(self, size: int, stream_idx: int | None = None):
        """Optionally capture ordinary recurrent rows as one-token verify rows.

        The staged SEQUENCE_LENGTH remains the full post-append length for
        LoopAhead's allocator. Attention instead reads POSITION as its prefix
        length, so the current token is included only once as the extend KV.
        """
        batch, backend, pp_proxy_tensors = super().capture_prepare(size, stream_idx)
        if (
            getattr(self, "singleton_verify_attention", False)
            and self.capture_role == "recurrent"
        ):
            backend = self.singleton_verify_attn_backend
            batch.forward_mode = ForwardMode.TARGET_VERIFY
            batch.global_forward_mode = ForwardMode.TARGET_VERIFY
            batch.seq_lens = batch.positions
            batch.spec_info = SimpleNamespace(
                custom_mask=backend.cuda_graph_custom_mask[:0],
                draft_token_num=1,
            )
            batch.loopahead_attn_backend = backend
        return batch, backend, pp_proxy_tensors

    def capture_one_shape(
        self,
        size: int,
        forward: Callable[..., RecurrentState | LogitsProcessorOutput],
        stream_idx: int | None = None,
        variant_label: str | None = None,
    ) -> None:
        """Wrap one model callable before upstream warmup and graph capture.

        size is the lane count for capture_role. forward is the model callable
        supplied by SGLang, possibly compile-wrapped. stream_idx/variant_label
        are upstream capture-key options. The parent stores the captured graph
        and its output; this method returns nothing in the supported SGLang API.
        """
        bs = size
        role = self.capture_role
        self.recurrent_metadata_banks[(role, bs)] = torch.empty(
            payload_size(bs),
            dtype=torch.uint8,
            device=self.req_pool_indices.device,
        )

        def role_forward(
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            forward_batch: ForwardBatch,
            **kwargs: Any,
        ) -> RecurrentState | LogitsProcessorOutput:
            """Record one role's data movement and forward in execution order.

            input_ids/positions are CUDA [B] graph inputs; forward_batch is the
            upstream capture batch, mutated to carry the role and state inputs.
            kwargs are forwarded unchanged. Pre/core return RecurrentState;
            post returns logits. Python runs during warmup/capture only.
            """
            forward_batch.recurrent_role = role
            grouped = getattr(self, 'causal_group_attn_backend', None) if role == 'recurrent' else None
            if grouped is not None:
                forward_batch.loopahead_attn_backend = grouped
            elif getattr(getattr(forward_batch, 'loopahead_attn_backend', None),
                         'loopahead_group_attention', None) is not None:
                # Capture batches may be reused; pre/post do NOT inherit the
                # core's grouped backend, which only accepts causal DECODE.
                del forward_batch.loopahead_attn_backend
            if role == "recurrent" and self.q1_layer_trace_enabled:
                forward_batch.loopahead_layer_trace = self.q1_layer_trace_normal
            if role == "recurrent" and hasattr(self, "q1_attn_normal_trace"):
                forward_batch.loopahead_attn_trace = self.q1_attn_normal_trace
                forward_batch.loopahead_q_trace = self.q1_attn_normal_q
                forward_batch.loopahead_attn_input_trace = self.q1_attn_normal_input
            self._capture_staged_metadata(bs, role, input_ids, positions, forward_batch)
            if role != "pre":
                self._capture_state_inputs(bs, role, forward_batch)
            self._capture_token_position_transfer(bs, role, input_ids, positions)
            if self.manages_recurrent_mapping(role):
                self._capture_mapping_and_attention_preamble(forward_batch)
            if role == "recurrent" and hasattr(self, "q1_attn_normal_core_input"):
                self.q1_attn_normal_core_input[:bs].copy_(forward_batch.hidden_states)
            if grouped is not None:
                from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
                with forward_context(ForwardContext(attn_backend=grouped)):
                    output = forward(input_ids, positions, forward_batch, **kwargs)
            else:
                output = forward(input_ids, positions, forward_batch, **kwargs)
            self._capture_state_scatter(bs, role, output)
            return output

        return super().capture_one_shape(
            size,
            role_forward,
            stream_idx=stream_idx,
            variant_label=variant_label,
        )

    def _capture_token_position_transfer(
        self,
        bs: int,
        role: str,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        """Record recurrent token/position scatter or post gather; pre is a no-op.

        input_ids/positions are CUDA [B] buffers for bs lanes. Recurrent saves
        them at STATE_INPUT bank indices; post restores the selected rows into
        its own batch order, replacing any dummy IDs staged by the caller.
        Triton kernels move the values device-to-device, without a CPU readback.
        """
        if role not in ("recurrent", "post"):
            return
        gather = role == "post"
        for values, bank in (
            (input_ids, self.recurrent_token_bank),
            (positions, self.recurrent_position_bank),
        ):
            source, destination = (bank, values) if gather else (values, bank)
            copy_state_rows(source, destination, self.state_input_slots[:bs], gather=gather)

    def _staged_metadata_views(
        self, role: str, bs: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (CUDA uint8 payload, int64 metadata [8, B]) without copying.

        role is pre/recurrent/post and bs is an exact captured width. Missing
        pairs raise ValueError. Both returned tensors alias the graph's upload
        destination; the payload also contains an int32 orig_seq_lens tail.
        """
        try:
            payload = self.recurrent_metadata_banks[(role, bs)]
        except KeyError as error:
            raise ValueError(f"{role} requires an exact CUDA graph width {bs}") from error
        rows, _ = payload_views(payload, bs)
        return payload, rows

    def _capture_staged_metadata(
        self,
        bs: int,
        role: str,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> None:
        """Seed one payload once, then record copies into shared graph buffers.

        bs/role select the payload; input_ids/positions and forward_batch supply
        safe initial CUDA capture values. Negative mapping-copy lengths disable
        KV allocation/map writes during capture. Replay consumes new values
        uploaded by DecodeBatchPool, not these Python initialization branches.
        Attention-free pre needs position/token/output slots; attention-free
        post needs only input slots. Attention roles copy all eight metadata rows.
        """
        _, values = self._staged_metadata_views(role, bs)
        key = (role, bs)
        if key not in self.recurrent_metadata_initialized:
            values.zero_()
            values[MetadataRow.REQUEST].copy_(forward_batch.req_pool_indices[:bs])
            values[MetadataRow.SEQUENCE_LENGTH].copy_(forward_batch.seq_lens[:bs])
            values[MetadataRow.POSITION].copy_(positions[:bs])
            values[MetadataRow.TOKEN].copy_(input_ids[:bs])
            values[MetadataRow.PARENT_REQUEST].copy_(forward_batch.req_pool_indices[:bs])
            values[MetadataRow.MAPPING_COPY_LENGTH].fill_(-1)
            slots = torch.arange(bs, dtype=torch.int64, device=values.device)
            values[MetadataRow.STATE_INPUT].copy_(slots)
            values[MetadataRow.STATE_OUTPUT].copy_(slots)
            self.recurrent_metadata_initialized.add(key)

        manages_mapping = self.manages_recurrent_mapping(role)
        if role == "pre" and not manages_mapping:
            transfers = (
                (self.positions, values[MetadataRow.POSITION]),
                (self.input_ids, values[MetadataRow.TOKEN]),
                (self.state_output_slots, values[MetadataRow.STATE_OUTPUT]),
            )
        elif role == "post" and not manages_mapping:
            # Attention-free tails read token, position, and hidden state from
            # the persistent lane banks. Only the selected lane IDs vary.
            transfers = (
                (self.state_input_slots, values[MetadataRow.STATE_INPUT]),
            )
        else:
            transfers = (
                (self.req_pool_indices, values[MetadataRow.REQUEST]),
                (self.seq_lens, values[MetadataRow.SEQUENCE_LENGTH]),
                (self.positions, values[MetadataRow.POSITION]),
                (self.input_ids, values[MetadataRow.TOKEN]),
                # TODO: Remove these two unused copies and their destination
                # allocations in capture(). Allocation/mapping kernels already
                # read PARENT_REQUEST and MAPPING_COPY_LENGTH from values directly.
                (
                    self.mapping_parent_req_pool_indices,
                    values[MetadataRow.PARENT_REQUEST],
                ),
                (
                    self.mapping_copy_lens,
                    values[MetadataRow.MAPPING_COPY_LENGTH],
                ),
                (self.state_input_slots, values[MetadataRow.STATE_INPUT]),
                (self.state_output_slots, values[MetadataRow.STATE_OUTPUT]),
            )

        for destination, source in transfers:
            destination[:bs].copy_(source)

    def _capture_ordinary_patch_graphs(self):
        enabled = any(os.environ.get(key, '0') == '1' for key in (
            'LOOPAHEAD_RAVEN_ORDINARY_PATCH_FUSED', 'LOOPAHEAD_RAVEN_ORDINARY_PATCH_CAPTURE'))
        if not enabled:
            return
        from .ordinary_core_k import RavenOrdinaryCoreKGraphs
        steps = int(os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_PATCH_GRAPH_STEPS', '4'))
        if not 2 <= steps <= 6:
            raise ValueError('causal patch fusion supports 2..6 consecutive native core steps')
        width = int(os.environ.get('LOOPAHEAD_RAVEN_ORDINARY_PATCH_ROWS', '6'))
        # Capture AFTER the original q1 graphs; do not alter their capture inputs.
        # CAPTURE-only provides a placebo arm with identical graph initialization.
        with torch.random.fork_rng(devices=[self.input_ids.device.index]):
            self.raven_ordinary_patch_graphs = {
                count: RavenOrdinaryCoreKGraphs(self, stride=count, max_width=width, causal=True)
                for count in range(2, steps + 1)}

    def direct_graph_payload(self, role: str, bs: int) -> torch.Tensor:
        """Return the mutable CUDA uint8 [payload_size(bs)] upload destination.

        DecodeBatchPool uses this for both attention-bearing decode and
        attention-free direct batches. role/bs must identify a captured graph.
        The caller orders upload before replay and before reusing the buffer;
        this returns shared storage, not a snapshot or a new allocation.
        """
        return self._staged_metadata_views(role, bs)[0]

    def manages_recurrent_mapping(self, role: str) -> bool:
        """Return whether this role graph owns KV mapping and attention setup.

        capture() selects roles with attention layers. Attention-free pre/post
        and unknown role names return False; this is not graph-width validation.
        """
        return role in self.recurrent_mapping_roles

    def _capture_state_inputs(
        self, bs: int, role: str, forward_batch: ForwardBatch
    ) -> None:
        """Attach per-width inputs and record hidden-state gather before forward.

        Called for recurrent/post only. STATE_INPUT maps bs batch rows to the
        persistent CUDA [capacity, hidden_size] bank. Gather fills model scratch
        [bs, hidden_size]; Raven injected state is gathered only for recurrent.
        forward_batch is mutated in place; Ouro's injected input stays None.
        """
        hidden, injected = self.model_runner.model.cuda_graph_inputs(bs)
        forward_batch.hidden_states = hidden
        forward_batch.injected = injected
        copy_state_rows(self.recurrent_hidden_bank, hidden, self.state_input_slots[:bs], gather=True)
        # Raven's injected prompt state is consumed only by the recurrent
        # adapter.  The post executor reads hidden alone, so gathering the
        # immutable injected row for post only adds a graph kernel and a full
        # state-row read/write.
        if injected is not None and role == "recurrent":
            copy_state_rows(self.recurrent_injected_bank, injected, self.state_input_slots[:bs], gather=True)

    def _capture_state_scatter(
        self,
        bs: int,
        role: str,
        output: RecurrentState | LogitsProcessorOutput,
    ) -> None:
        """Record pre/core output writes to STATE_OUTPUT bank slots; skip post.

        output must be RecurrentState for pre/core, with hidden [bs, hidden_size].
        Pre also stores Raven's injected state; core preserves that existing
        bank. Slots are lane-state indices, not the current batch row numbers.
        An invalid pre/core output raises TypeError during warmup/capture.
        """
        if role not in ("pre", "recurrent"):
            return
        if not isinstance(output, RecurrentState):
            raise TypeError(f"{role} graph returned an invalid recurrent state")
        copy_state_rows(output.hidden, self.recurrent_hidden_bank, self.state_output_slots[:bs], gather=False)
        # Pre initializes Raven's injected state.  Recurrent never mutates it,
        # so scattering it again after every recurrent graph is redundant.
        if output.injected is not None and role == "pre":
            copy_state_rows(output.injected, self.recurrent_injected_bank, self.state_output_slots[:bs], gather=False)

    def _capture_mapping_and_attention_preamble(
        self, forward_batch: ForwardBatch
    ) -> None:
        """Record slot allocation -> request mapping -> attention metadata setup.

        forward_batch is the attention-bearing role's fixed capture batch.
        Allocate one KV slot per active metadata row, copy a fork's prefix map
        if needed, and append the new slot. CPU DecodeSlotPool reservations must
        match those allocations at replay. Attention setup runs after the map
        update on the same stream, despite its upstream 'out_graph' method name.
        """
        bs = forward_batch.batch_size
        _, values = self._staged_metadata_views(forward_batch.recurrent_role, bs)
        allocate_decode_slots(
            self.decode_slots.free_slots,
            self.decode_slots.allocation_cursor,
            values[MetadataRow.MAPPING_COPY_LENGTH],
            self.out_cache_loc[:bs],
        )
        from .ordinary_causal import ordinary_causal_enabled
        mapping_update = update_causal_request_mapping if ordinary_causal_enabled() else update_request_mapping
        mapping_update(
            self.model_runner.req_to_token_pool.req_to_token,
            values[MetadataRow.REQUEST],
            values[MetadataRow.PARENT_REQUEST],
            values[MetadataRow.MAPPING_COPY_LENGTH],
            values[MetadataRow.POSITION],
            self.out_cache_loc[:bs],
        )
        # SGLang normally runs this from DecodeCudaGraphRunner.load_batch,
        # outside the graph. LoopAhead owns fixed-shape graph buffers and stages all
        # varying inputs before replay, so the Triton buffer-update kernels are
        # graph-safe here. This restores the original mapping -> metadata ->
        # attention ordering without exposing per-role setup kernels between
        # token decisions.
        attn = getattr(
            forward_batch, "loopahead_attn_backend", self.attn_backend
        )
        if getattr(attn, 'loopahead_group_attention', None) is not None:
            forward_batch.loopahead_group_parents = values[MetadataRow.PARENT_REQUEST]
            forward_batch.loopahead_group_copies = values[MetadataRow.MAPPING_COPY_LENGTH]
        attn.init_forward_metadata_out_graph(forward_batch)
        arena = self.q1_final_prefix
        if forward_batch.recurrent_role == 'post' and arena.captured:
            arena.apply(attn, arena.control(('ordinary', bs), bs))

    def begin_recurrent_request(self, allocated_slots: int) -> None:
        """Reset decode slot ownership/ring after this request's eager prefill.

        allocated_slots counts the initial allocator range already occupied by
        prefill, not requests or lanes. RecurrentRequest.prefill calls this once;
        earlier request GPU work must have completed before resetting the ring.
        """
        self.decode_slots.begin(allocated_slots)
        grouped = getattr(self, 'causal_group_attn_backend', None)
        if grouped is not None:
            grouped.loopahead_group_attention.reset()
        joint_counts = getattr(self, 'joint_group_attention_counts', None)
        if joint_counts is not None:
            joint_counts.zero_()

    def release_decode_slots(self, slots: Iterable[int]) -> None:
        """Recycle CPU-tracked KV IDs released by the branch manager.

        slots contains IDs owned exclusively by pruned graph cursors, not bank
        indices or K/V tensors. This changes ownership without clearing K/V;
        later allocation may refill the GPU ring. Stream ordering must protect
        any still-pending GPU use before the same slot is written again.
        """
        self.decode_slots.release(slots)

    def graph_decode_locs(self, count: int) -> tuple[torch.Tensor, list[int]]:
        """Reserve count KV slots; return (GPU output view, CPU slot ID list).

        DecodeBatchPool calls this before an attention-role replay, once per
        allocation batch. The CUDA out_cache_loc[:count] view is filled later
        by the captured allocator kernel; it does not yet contain this call's
        reserved IDs. CPU exhaustion raises before replay instead of wrapping
        into live slots. Recycled ring entries are uploaded only when needed.
        """
        slots = self.decode_slots.allocate(count)
        return self.out_cache_loc[:count], slots

    def can_run_graph(self, forward_batch: ForwardBatch) -> bool:
        """Check exact role/width eligibility, then ask the upstream backend.

        Replacement embeddings, unknown roles, and uncaptured widths return
        False. Used by the generic runner dispatcher; LoopAhead execute_exact()
        bypasses this check and validates role/width in load_batch instead.
        No model execution occurs here; graph-key lookup may populate its cache.
        """
        role = getattr(forward_batch, "recurrent_role", None)
        if forward_batch.replace_embeds is not None:
            return False
        if role not in self.role_batch_sizes:
            return False
        raw_bs = forward_batch.batch_size
        if raw_bs not in self.role_batch_sizes[role]:
            return False
        graph_key = self._graph_key(forward_batch, role, raw_bs)
        return self.backend.can_run(forward_batch, graph_key)

    def _graph_key(
        self, forward_batch: ForwardBatch, role: str, raw_bs: int
    ) -> ShapeKey:
        """Return/cache a ShapeKey for (role, exact width, upstream LoRA variant).

        forward_batch supplies LoRA IDs when that upstream option is enabled.
        raw_bs is the unpadded lane count. Cache misses set _active_role before
        key construction. This only builds a key; it does not capture a graph
        or certify that the requested model feature is supported by LoopAhead.
        """
        variant = (
            self._resolve_lora_variant(forward_batch)
            if self.model_runner.server_args.enable_lora
            else None
        )
        cache_key = (role, raw_bs, variant)
        graph_key = self.recurrent_graph_keys.get(cache_key)
        if graph_key is None:
            self._active_role = role
            graph_key = self._make_graph_key(raw_bs, variant_label=variant)
            self.recurrent_graph_keys[cache_key] = graph_key
        return graph_key

    def load_batch(
        self,
        forward_batch: ForwardBatch,
        pp_proxy_tensors: PPProxyTensors | None = None,
    ) -> None:
        """Validate a staged batch and select its exact role/width replay key.

        forward_batch supplies role, width, and any variant metadata; its packed
        GPU inputs were already uploaded by DecodeBatchPool. Reject PP proxies,
        PDMux streams, unknown roles, and uncaptured widths. No padding, generic
        buffer fill, or attention setup happens here; the graph owns those
        required metadata operations. This mutates runner replay-selection state.
        """
        if pp_proxy_tensors is not None:
            raise ValueError("LoopAhead does not support pipeline-parallel proxies")
        if self.enable_pdmux:
            raise ValueError("LoopAhead does not support PDMux graph streams")
        role = getattr(forward_batch, "recurrent_role", None)
        if role not in self.role_batch_sizes:
            raise ValueError(f"invalid LoopAhead CUDA graph role: {role!r}")
        raw_bs = forward_batch.batch_size
        if raw_bs not in self.role_batch_sizes[role]:
            raise ValueError(f"{role} requires an exact CUDA graph width {raw_bs}")

        self._active_role = role
        self.raw_bs = raw_bs
        self.raw_num_token = raw_bs * self.num_tokens_per_bs
        self.bs = raw_bs
        self._replay_graph_key = self._graph_key(forward_batch, role, raw_bs)

    def execute(
        self,
        forward_batch: ForwardBatch,
        pp_proxy_tensors: PPProxyTensors | None = None,
    ) -> RecurrentState | LogitsProcessorOutput:
        """Select/replay one staged role graph and expose its reusable output.

        load_batch validates forward_batch and rejects non-None PP proxies.
        Post returns the backend's logits object; pre/core wrap captured hidden
        and injected views with this batch's positions. No output tensor is
        cloned and no completion synchronization is added. Consumers must use
        or copy the data before later graph execution reuses its storage.
        """
        role = getattr(forward_batch, "recurrent_role", None)
        self.load_batch(forward_batch, pp_proxy_tensors)
        output = self.backend.replay(self._replay_graph_key, forward_batch)

        if role == "post":
            if not hasattr(output, "next_token_logits"):
                raise TypeError("post CUDA graph returned invalid logits")
            return output

        # Pre/core graphs intentionally return recurrent state rather than a
        # causal-LM output. Exact LoopAhead graph widths need no generic padding
        # or output adapter.
        if not isinstance(output, RecurrentState):
            raise TypeError(f"{role} CUDA graph returned an invalid state")

        return RecurrentState(
            hidden=output.hidden[: self.raw_num_token],
            positions=forward_batch.positions,
            injected=(None if output.injected is None else output.injected[: self.raw_num_token]),
        )

    def execute_exact(
        self, forward_batch: ForwardBatch
    ) -> RecurrentState | LogitsProcessorOutput:
        """Replay a LoopAhead-owned exact-width role graph.

        DecodeBatchPool only emits role/width pairs captured by this runner, so
        the generic ModelRunner feature dispatcher and duplicate eligibility
        pass are unnecessary. load_batch remains the validation boundary.
        RecurrentRequest._forward calls this for graph-mode batches; eager
        prefill uses ModelRunner.forward instead. Reject non-graph modes and
        return execute()'s shared state/logits output without copying or waiting.
        """
        if not forward_batch.forward_mode.is_cuda_graph():
            raise ValueError("execute_exact requires a CUDA-graph batch")
        return self.execute(forward_batch)
