"""Graph-private q1 read-index controls over an append-only FINAL slot map.

No req_to_token entries, KV tensors, core states or final/q2 read indices are
changed. Slot IDs are copied before branch pruning; holding a request row
would be unsafe when that row is detached/recycled. Confirmed slots retain
their existing selected-path ownership, with no second physical allocation.
"""
import os

import torch
import triton
import triton.language as tl

from .metadata import _PinnedUploadSlot


@triton.jit
def _overlay(indices, indptr, final_slots, limits, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    start = tl.load(indptr + row)
    end = tl.load(indptr + row + 1)
    limit = tl.minimum(tl.load(limits + row), end - start)
    for block in range(0, limit, BLOCK):
        pos = block + tl.arange(0, BLOCK)
        slots = tl.load(final_slots + pos, mask=pos < limit, other=0)
        tl.store(indices + start + pos, slots, mask=pos < limit)


class PrefixUpload(_PinnedUploadSlot):
    def __init__(self, width):
        super().__init__()
        self.host = torch.zeros(width, dtype=torch.int32, pin_memory=True)
        self.values = self.host.numpy()

    def stage(self, limits, destination):
        if len(limits) != destination.numel():
            raise ValueError('q1 FINAL prefix upload width mismatch')
        self._wait_for_upload()
        self.values[:] = limits
        destination.copy_(self.host, non_blocking=True)
        self._record_upload(destination.device)


class Q1FinalPrefixArena:
    def __init__(self, graph):
        self.mode = os.environ.get('LOOPAHEAD_RAVEN_Q1_FINAL_PREFIX', 'off')
        if self.mode not in ('off', 'prompt', 'committed'):
            raise ValueError('q1 FINAL prefix must be off, prompt or committed')
        capture = os.environ.get('LOOPAHEAD_RAVEN_Q1_FINAL_PREFIX_CAPTURE', '0')
        if capture not in ('0', '1'):
            raise ValueError('q1 FINAL prefix capture must be 0 or 1')
        self.captured = capture == '1' or self.mode != 'off'
        self.controls = {}
        if not self.captured:
            return
        runner = graph.model_runner
        if (runner.model.spec.family != 'raven' or runner.tp_group.world_size != 1
                or runner.server_args.page_size != 1
                or graph.attn_backend.sliding_window_size not in (None, -1, 0)):
            raise ValueError('q1 FINAL prefix requires Raven TP1/page1/nonwindow DECODE')
        if os.environ.get('LOOPAHEAD_RAVEN_JOINT_Q1_POST_CHECK', '0') == '1':
            raise ValueError('q1 FINAL prefix experiment uses separate fixed-state diagnostics')
        mapping = runner.req_to_token_pool.req_to_token
        self.final_slots = torch.zeros(mapping.shape[1], dtype=mapping.dtype, device=mapping.device)

    def control(self, key, width):
        if key not in self.controls:
            self.controls[key] = torch.zeros(width, dtype=torch.int32, device=self.final_slots.device)
        if self.controls[key].numel() != width:
            raise ValueError('q1 prefix graph-private control width changed')
        return self.controls[key]

    def apply(self, attn, limits):
        _overlay[(limits.numel(),)](attn.cuda_graph_kv_indices, attn.kv_indptr,
                                  self.final_slots, limits, BLOCK=256)

    def stage(self, request, key, limits):
        destination = self.controls[key]
        upload = request.batches._acquire(('q1_final_prefix', key),
                                         lambda: PrefixUpload(destination.numel()))
        upload.stage(limits, destination)
