"""K real shared-core iterations in one graph and one metadata upload.

Only hidden/injected carry across roles. Each iteration still allocates its
own ordinary KV, rebuilds attention indices, and uses its own tree role KV.
No result is published until the same K iterations and q1 post have run.
"""
from copy import copy
from dataclasses import dataclass
import math
import os
from types import SimpleNamespace

import torch
from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend

from .joint_core import validate_joint_rows
from .metadata import MetadataRow, payload_size, payload_views
from .ordinary_causal import causal_cursor_views
from .ordinary_core_k import CoreKUpload, commit_core_cursors, fill_core_metadata
from .raven_private_decode import private_triton_backend


def joint_k_layout(normal, tree):
    width = normal + tree
    metadata_bytes = payload_size(width)
    footer = (metadata_bytes + 7) // 8 * 8
    return metadata_bytes, footer, footer + 8 * (width + 1)


def validate_joint_cycle(cursors_by_step, views_by_step, records, slots):
    if not records or len(cursors_by_step) != len(records) or len(views_by_step) != len(records):
        raise ValueError('joint K role count mismatch')
    positions = None
    destinations = set()
    reserved = set()
    for step, (cursors, views, record) in enumerate(zip(cursors_by_step, views_by_step, records, strict=True)):
        role, stage, tree_cursor, prefix, tree_slots = record
        if role != 'core' or stage != step:
            raise ValueError('joint K must begin at real q1 core zero')
        validate_joint_rows(cursors, tree_cursor, prefix, slots)
        current = [view.seq_len for view in views]
        if len(views) != len(slots) or (positions is not None and current != positions):
            raise ValueError('joint K input token positions changed between roles')
        positions = current
        # Recurrent roles must not share mutable destination mappings or KV.
        rows = {cursor.req_pool_idx for cursor in cursors} | {tree_cursor.req_pool_idx}
        if rows & destinations or len(set(tree_slots)) != len(tree_slots) or reserved.intersection(tree_slots):
            raise ValueError('joint K roles alias KV ownership')
        destinations.update(rows)
        reserved.update(tree_slots)


@dataclass
class JointKShape:
    payload: object
    metadata_stride: int
    steps: tuple
    key: object


class RavenJointCoreKGraphs:
    def __init__(self, joint):
        self.joint, self.graph = joint, joint.graph
        self.stride = int(self.graph.model_runner.server_args.recurrent_step_size)
        if self.stride < 1:
            raise ValueError('joint K needs a positive recurrence stride')
        self.enabled = os.environ.get('LOOPAHEAD_RAVEN_JOINT_Q1_K', '0') == '1'
        self.check = os.environ.get('LOOPAHEAD_RAVEN_JOINT_Q1_K_CHECK', '0') == '1'
        self.backend = FullCudaGraphBackend(self.graph)
        self.shapes = {}
        maximum = int(os.environ.get('LOOPAHEAD_RAVEN_JOINT_Q1_K_MAX_NORMAL',
            os.environ.get('LOOPAHEAD_RAVEN_JOINT_Q1_MAX_NORMAL', '16')))
        if maximum < 1:
            raise ValueError('joint K normal width must be positive')
        for (normal, tree), base in joint.shapes.items():
            if normal <= maximum:
                self._capture(base)
        self.cost_probe = None
        directory = os.environ.get('LOOPAHEAD_RAVEN_JOINT_COST_DIR')
        if directory:
            from .joint_core_cost_probe import RavenJointCostProbe
            self.cost_probe = RavenJointCostProbe(self, directory)
        self.tree_cost_probe = None
        tree_cost_directory = os.environ.get('LOOPAHEAD_RAVEN_TREE_COST_DIR')
        if tree_cost_directory:
            if directory:
                raise ValueError('run joint-cost and tree-admission cost diagnostics separately')
            from .raven_tree_cost_probe import RavenTreeCostProbe
            self.tree_cost_probe = RavenTreeCostProbe(self, tree_cost_directory)

    def supports(self, normal, tree, steps):
        return (self.enabled and self.joint.mode == 'joined' and steps == self.stride
                and (normal, tree) in self.shapes)

    def _capture(self, base):
        n, t = base.normal, base.tree
        width = n + t
        meta, footer, stride = joint_k_layout(n, t)
        packed = torch.zeros(self.stride * stride, device=base.payload.device, dtype=torch.uint8)
        # Independent input/output and attention arena, never the ordinary or
        # per-step joint graph scratch. All K roles use this arena sequentially.
        arena = copy(base)
        for name in ('hidden', 'injected', 'tree_hidden', 'tree_injected', 'ancestors', 'sums'):
            setattr(arena, name, getattr(base, name).clone())
        arena.attn = private_triton_backend(base.attn)
        if getattr(base, 'group_attn', None) is not None:
            from .causal_group_attention import configure_joint_group_attention
            arena.group_attn = configure_joint_group_attention(self.joint.graph, width)
        steps = []
        for step in range(self.stride):
            shape = copy(arena)
            chunk = packed[step * stride:(step + 1) * stride]
            shape.payload = chunk[:meta]
            values, original = payload_views(shape.payload, width)
            values[MetadataRow.SEQUENCE_LENGTH].fill_(1)
            values[MetadataRow.MAPPING_COPY_LENGTH].fill_(-1)
            values[MetadataRow.STATE_INPUT].fill_(-1)
            values[MetadataRow.STATE_OUTPUT].fill_(-1)
            original.fill_(1)
            extra = chunk[footer:].view(torch.int64)
            shape.cache, shape.prefix = extra[:width], extra[width:]
            shape.batch = copy(base.batch)
            for field, row in (('input_ids', MetadataRow.TOKEN), ('positions', MetadataRow.POSITION),
                               ('req_pool_indices', MetadataRow.REQUEST), ('seq_lens', MetadataRow.SEQUENCE_LENGTH)):
                setattr(shape.batch, field, values[row])
            shape.batch.orig_seq_lens = original
            shape.batch.out_cache_loc = shape.cache
            steps.append(shape)
        key = ShapeKey(size=width, variant_label=f'joint_q1_k{self.stride}_{n}_{t}')
        cycle = JointKShape(packed, stride, tuple(steps), key)
        with graph_capture() as context:
            with self.backend.capture_session(context.stream):
                arena.attn.init_forward_metadata_out_graph(steps[0].batch, in_capture=True)
                self.backend.capture_one(key, lambda: self._run(cycle))
        self.shapes[(n, t)] = cycle

    def _run(self, cycle, *, mode='joined', model_forward=None):
        for offset, step in enumerate(cycle.steps):
            result = self.joint._run(step, mode, gather=offset == 0,
                                     scatter=offset == self.stride - 1,
                                     model_forward=model_forward)
        return result

    def execute(self, request, pending, start_stages, tokens, branches, parents, slots):
        n, t = len(tokens), pending.graph_width
        if pending.joint_core_steps or pending.joint_normal_width != n:
            raise ValueError('joint K cannot resume a partial or resized q1 task')
        cycle = self.shapes[(n, t)]
        records = pending.raven_parallel_roles[1:-1]
        if len(records) != self.stride:
            raise ValueError('joint K does not cover the full q1 endpoint')
        absolute = getattr(request, '_ordinary_causal_positions', None)
        pairs = []
        for offset in range(self.stride):
            stages = [stage + offset for stage in start_stages]
            if absolute is not None:
                pairs.append(causal_cursor_views(request.branch_manager, 'core', stages, branches, parents,
                                                  [absolute[branch] for branch in branches]))
            else:
                cursors = request.branch_manager.get_or_create_cursors('core', stages, branches, parents)
                pairs.append((cursors, cursors))
        cursors_by_step, views_by_step = zip(*pairs, strict=True)
        validate_joint_cycle(cursors_by_step, views_by_step, records, slots)
        upload = request.batches._acquire(('joint_k', n, t, self.stride), lambda: CoreKUpload(cycle))
        upload._wait_for_upload()
        meta, footer, stride = joint_k_layout(n, t)
        depths = (*pending.tree.depths, *((0,) * (t - pending.tree.node_count)))
        for offset, (views, record) in enumerate(zip(views_by_step, records, strict=True)):
            _, _, cursor, prefix, tree_slots = record
            tree_views = [SimpleNamespace(req_pool_idx=cursor.req_pool_idx, seq_len=prefix + depth,
                                          pending_parent_req_pool_idx=None) for depth in depths]
            if getattr(cycle.steps[0], 'group_attn', None) is not None:
                from .causal_group_attention import joint_tree_views
                tree_views = joint_tree_views(pending.tree, n, t, cursor.req_pool_idx, prefix)
            chunk = upload.host[offset * stride:(offset + 1) * stride]
            fill_core_metadata(chunk[:meta], [*views, *tree_views], [*tokens, *pending.joint_ids],
                               [*slots, *([-1] * t)])
            extra = chunk[footer:].view(torch.int64).numpy()
            extra[:n] = 0  # Overwritten by the ordinary GPU allocation ring.
            extra[n:n+t] = tree_slots
            extra[-1] = prefix
        reserved = self.graph.decode_slots.allocate(n * self.stride)
        tree_slots = {slot for record in records for slot in record[-1]}
        if len(set(reserved)) != len(reserved) or tree_slots.intersection(reserved):
            raise RuntimeError('joint K ordinary/tree physical slots alias')
        cycle.payload.copy_(upload.host, non_blocking=True)
        upload._record_upload(cycle.payload.device)
        torch.cuda.current_stream(cycle.payload.device).wait_event(pending.joint_pre_done)
        first = cycle.steps[0]
        first.tree_hidden.copy_(pending.hidden)
        first.tree_injected.copy_(pending.reference_injected)
        first.ancestors.copy_(pending.joint_ancestors)
        first.sums.copy_(pending.joint_sums)
        if self.cost_probe is not None:
            self.cost_probe.run(request, pending, cycle, slots, reserved, records, start_stages)
        if self.tree_cost_probe is not None:
            self.tree_cost_probe.run(request, pending, cycle, slots, reserved, records, start_stages)
        if self.check and not getattr(request, '_joint_core_k_checked', False):
            self._compare(request, cycle, slots, reserved, records)
            request._joint_core_k_checked = True
        else:
            self.backend.replay(cycle.key, cycle.steps[-1].batch)
        pending.hidden.copy_(first.tree_hidden)
        commit_core_cursors(cursors_by_step, reserved)
        pending.joint_core_steps += self.stride
        self.joint.record_tile_work(request, n, t, self.stride)
        return cycle.steps[-1].batch

    def _compare(self, request, cycle, slots, reserved, records):
        """Same slots/input: per-step joint reference vs carried K graph."""
        graph, first = self.graph, cycle.steps[0]
        n, t = first.normal, first.tree
        mapping = graph.model_runner.req_to_token_pool.req_to_token
        device = mapping.device
        state_ids = torch.tensor(slots, device=device)
        row_ids = torch.cat([payload_views(step.payload, n + t)[0][MetadataRow.REQUEST, :n]
                             for step in cycle.steps])
        kv_ids = torch.tensor([*reserved, *(slot for record in records for slot in record[-1])], device=device)
        saved = (mapping.index_select(0, row_ids).clone(),
                 graph.recurrent_hidden_bank.index_select(0, state_ids).clone(),
                 graph.decode_slots.allocation_cursor.clone(), first.tree_hidden.clone())
        base = self.joint.shapes[(n, t)]
        base.tree_hidden.copy_(first.tree_hidden)
        base.tree_injected.copy_(first.tree_injected)
        base.ancestors.copy_(first.ancestors)
        base.sums.copy_(first.sums)
        for step in cycle.steps:
            base.payload.copy_(step.payload)
            base.prefix.copy_(step.prefix)
            base.cache[n:].copy_(step.cache[n:])
            self.joint.backend.replay(base.key, base.batch)
        expected = base.hidden.clone()
        pool = graph.model_runner.token_to_kv_pool
        layers = graph.model_runner.model.attention_layers['recurrent']
        buffers = [buffer for layer in layers for buffer in
                   (pool.get_key_buffer(layer.layer_id), pool.get_value_buffer(layer.layer_id))]
        kv = [buffer.index_select(0, kv_ids).clone() for buffer in buffers]
        mapping.index_copy_(0, row_ids, saved[0])
        graph.recurrent_hidden_bank.index_copy_(0, state_ids, saved[1])
        graph.decode_slots.allocation_cursor.copy_(saved[2])
        first.tree_hidden.copy_(saved[3])
        self.backend.replay(cycle.key, cycle.steps[-1].batch)
        hidden_error = float((first.hidden.float() - expected.float()).abs().max())
        kv_errors = [float((buffer.index_select(0, kv_ids).float() - reference.float()).abs().max())
                     for buffer, reference in zip(buffers, kv, strict=True)]
        if not math.isfinite(hidden_error) or any(not math.isfinite(error) for error in kv_errors):
            raise RuntimeError('non-finite hidden/KV in joint K diagnostic')
        kv_error = max(kv_errors)
        request.joint_core_k_checks = getattr(request, 'joint_core_k_checks', 0) + 1
        request.joint_core_k_hidden_max_error = max(getattr(request, 'joint_core_k_hidden_max_error', 0.), hidden_error)
        request.joint_core_k_kv_max_error = max(getattr(request, 'joint_core_k_kv_max_error', 0.), kv_error)
        if hidden_error or kv_error:
            raise RuntimeError(f'joint K differs from per-step shared core: hidden={hidden_error}, KV={kv_error}')
