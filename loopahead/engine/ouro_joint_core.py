"""Ouro q1/ordinary shared core, with private attention-free tree pre/post.

The ordinary batch and tree keep disjoint KV destinations. Reuse the tested
causal index builder, never append tree siblings to ordinary request mappings.
Only K1 is admitted: this is a q1 core replacement, not an extra iteration.
"""
from copy import copy
import os

import torch
from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend

from ..modeling.contracts import RecurrentState
from .joint_core import RavenJointCoreGraphs


class OuroJointCoreGraphs(RavenJointCoreGraphs):
    family = 'ouro'

    def __init__(self, graph):
        model = graph.model_runner.model
        if (graph.model_runner.server_args.recurrent_step_size != 1
                or model.attention_layers['pre'] or model.attention_layers['post']
                or graph.recurrent_injected_bank is not None):
            raise ValueError('Ouro joint core requires K1, no pre/post attention or injected state')
        self.inline_pre = self._flag('INLINE_PRE')
        self.inline_post = self._flag('INLINE_POST')
        self.pack_metadata = self._flag('PACK_METADATA')
        super().__init__(graph)
        self.io_backend = FullCudaGraphBackend(graph)
        self.io = {}
        for width in graph.q1_tree_graph_widths:
            self._capture_io(width)
        probe_directory = os.environ.get('LOOPAHEAD_OURO_CORE_PROBE_DIR')
        if probe_directory:
            from .ouro_core_probe import OuroCoreProbe
            self.fixed_state_probe = OuroCoreProbe(self, probe_directory)
        projection_directory = os.environ.get('LOOPAHEAD_OURO_PROJECTION_PROBE_DIR')
        if projection_directory:
            if probe_directory:
                raise ValueError('run fixed-core and projection diagnostics separately')
            from .ouro_projection_probe import OuroProjectionProbe
            self.projection_probe = OuroProjectionProbe(self, projection_directory)
        qkv_directory = os.environ.get('LOOPAHEAD_OURO_QKV_CORE_PROBE_DIR')
        if qkv_directory:
            if probe_directory or projection_directory:
                raise ValueError('run QKV cold-core diagnostic separately')
            from .ouro_qkv_core_probe import OuroQKVCoreProbe
            self.projection_probe = OuroQKVCoreProbe(self,qkv_directory)
        rope_directory = os.environ.get('LOOPAHEAD_OURO_ROPE_CORE_PROBE_DIR')
        if rope_directory:
            if probe_directory or projection_directory or qkv_directory:
                raise ValueError('run RoPE core diagnostic separately')
            from .ouro_rope_core_probe import OuroRopeCoreProbe
            self.projection_probe = OuroRopeCoreProbe(self,rope_directory)
        norm_directory = os.environ.get('LOOPAHEAD_OURO_NORM_CORE_PROBE_DIR')
        if norm_directory:
            if probe_directory or projection_directory or qkv_directory or rope_directory:
                raise ValueError('run norm core diagnostic separately')
            from .ouro_norm_core_probe import OuroNormCoreProbe
            self.projection_probe = OuroNormCoreProbe(self, norm_directory)
        thinking_kernel_directory = os.environ.get('LOOPAHEAD_OURO_THINKING_KERNEL_PROBE_DIR')
        if thinking_kernel_directory:
            if probe_directory or projection_directory or qkv_directory or rope_directory or norm_directory:
                raise ValueError('run Thinking projection/core diagnostic separately')
            from .ouro_thinking_kernel_probe import OuroThinkingKernelProbe
            self.projection_probe = OuroThinkingKernelProbe(self, thinking_kernel_directory)

    @staticmethod
    def _flag(name):
        value = os.environ.get('LOOPAHEAD_OURO_JOINT_Q1_' + name, '0')
        if value not in ('0', '1'):
            raise ValueError(f'Ouro joint {name} must be 0 or 1')
        return value == '1'

    def _run(self, shape, mode, *, gather=True, scatter=True):
        """Capture IO around the unchanged core, without host staging/replay.

        Tree PRE is attention-free and uses the same IDs/positions already
        uploaded with the ordinary batch. POST sees only tree rows, so its
        GEMM row count is unchanged. KV, core grouping and ordinary state
        publication are exactly the shared-core implementation's.
        """
        batch = copy(shape.batch)
        batch.batch_size = shape.tree
        for field in ('input_ids', 'positions', 'req_pool_indices', 'seq_lens',
                      'orig_seq_lens', 'out_cache_loc'):
            setattr(batch, field, getattr(shape.batch, field)[shape.normal:])
        batch.loopahead_all_logits = True
        model = self.graph.model_runner.model
        if self.inline_pre and gather:
            shape.tree_hidden.copy_(model.pre_executor(
                batch.input_ids, batch.positions, batch).hidden)
        state = super()._run(shape, mode, gather=gather, scatter=scatter)
        if self.inline_post:
            logits = model.post_executor(RecurrentState(
                state.hidden[shape.normal:], batch.positions),
                batch.input_ids, batch).next_token_logits
            return state, logits
        return state

    def _capture_io(self, width):
        graph = self.graph
        batch = copy(graph.q1_tree_graphs[width]['batch'])
        batch.input_ids = torch.zeros_like(batch.input_ids)
        batch.positions = torch.zeros_like(batch.positions)
        hidden = torch.zeros_like(graph.recurrent_hidden_bank[:width])
        model = graph.model_runner.model
        pre_key = ShapeKey(size=width, variant_label='ouro_joint_q1_pre')
        post_key = ShapeKey(size=width, variant_label='ouro_joint_q1_post')
        with graph_capture() as context:
            with self.io_backend.capture_session(context.stream):
                self.io_backend.capture_one(pre_key, lambda: model.pre_executor(
                    batch.input_ids, batch.positions, batch).hidden)
                self.io_backend.capture_one(post_key, lambda: model.post_executor(
                    RecurrentState(hidden, batch.positions), batch.input_ids, batch).next_token_logits)
        self.io[width] = (batch, hidden, pre_key, post_key)

    def pre(self, ids, positions):
        batch, _, key, _ = self.io[ids.numel()]
        batch.input_ids.copy_(ids)
        batch.positions.copy_(positions)
        return self.io_backend.replay(key, batch)

    def post(self, pending):
        batch, hidden, _, key = self.io[pending.graph_width]
        # Copy task-owned data; pre scratch from a later width is irrelevant.
        ids, positions = pending.keepalive[2:4]
        batch.input_ids.copy_(ids)
        batch.positions.copy_(positions)
        hidden.copy_(pending.hidden)
        return self.io_backend.replay(key, batch)
