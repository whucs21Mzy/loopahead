"""Decode-kernel attention metadata for an LOOPAHEAD tree or causal block.

Every row has one query and its own prefix-plus-ancestor KV list. The model
still projects all rows together and writes all their KV slots before the
ordinary SGLang split-KV DECODE attention kernel reads those lists.
"""

from __future__ import annotations

from types import MethodType

import torch
import triton
import triton.language as tl

from sglang.srt.model_executor.forward_batch_info import ForwardMode


@triton.jit
def _pack_mask_ancestors(mask, prefix_length, ancestors, cumulative,
                         WIDTH: tl.constexpr, TILE: tl.constexpr):
    """Compact the existing tree mask entirely on GPU, including self rows."""
    rows = tl.arange(0, TILE)
    cols = tl.arange(0, TILE)
    prefix = tl.load(prefix_length)
    valid = (rows[:, None] < WIDTH) & (cols[None, :] < WIDTH)
    visible = tl.load(mask + rows[:, None] * (prefix + WIDTH) + prefix + cols[None, :],
                      mask=valid, other=0).to(tl.int32)
    counts = tl.sum(visible, axis=1)
    offsets = tl.cumsum(visible, axis=1) - 1
    tl.store(ancestors + rows[:, None] * WIDTH + offsets, cols[None, :],
             mask=valid & (visible != 0))
    tl.store(cumulative, 0)
    tl.store(cumulative + rows + 1, tl.cumsum(counts), mask=rows < WIDTH)


@triton.jit
def _build_decode_tree_indices(
    req_to_token,
    request_indices,
    prefix_length,
    draft_slots,
    ancestors,
    ancestor_cumsum,
    kv_indptr,
    kv_indices,
    sequence_lengths,
    width: tl.constexpr,
    request_stride: tl.constexpr,
    prefix_tile: tl.constexpr,
    ancestor_tile: tl.constexpr,
):
    row = tl.program_id(0)
    prefix = tl.load(prefix_length).to(tl.int32)
    request = tl.load(request_indices).to(tl.int32)
    ancestor_start = tl.load(ancestor_cumsum + row).to(tl.int32)
    ancestor_end = tl.load(ancestor_cumsum + row + 1).to(tl.int32)
    ancestor_count = ancestor_end - ancestor_start
    start = row * prefix + ancestor_start

    tl.store(kv_indptr + row, start)
    if row == width - 1:
        tl.store(kv_indptr + width, start + prefix + ancestor_count)
    tl.store(sequence_lengths + row, prefix + ancestor_count)

    offsets = tl.arange(0, prefix_tile)
    for tile in range(tl.cdiv(prefix, prefix_tile)):
        positions = tile * prefix_tile + offsets
        slots = tl.load(
            req_to_token + request * request_stride + positions,
            mask=positions < prefix,
            other=0,
        )
        tl.store(kv_indices + start + positions, slots, mask=positions < prefix)

    positions = tl.arange(0, ancestor_tile)
    draft_rows = tl.load(
        ancestors + row * width + positions,
        mask=positions < ancestor_count,
        other=0,
    ).to(tl.int32)
    slots = tl.load(draft_slots + draft_rows, mask=positions < ancestor_count, other=0)
    tl.store(
        kv_indices + start + prefix + positions,
        slots,
        mask=positions < ancestor_count,
    )


def causal_ancestors(width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed ancestry of a width-token chain, including every node itself."""
    rows = torch.zeros((width, width), dtype=torch.int32, device=device)
    for row in range(width):
        rows[row, : row + 1] = torch.arange(row + 1, dtype=torch.int32, device=device)
    cumsum = torch.tensor(
        [row * (row + 1) // 2 for row in range(width + 1)],
        dtype=torch.int32,
        device=device,
    )
    return rows, cumsum


def _init_decode_tree_metadata(self, batch, in_capture: bool = False) -> None:
    """Build graph-replayable per-node DECODE indices before model execution."""
    width = self.loopahead_decode_tree_width
    if in_capture:
        self.forward_metadata = self._build_cuda_graph_forward_metadata(
            width, ForwardMode.DECODE, None, None
        )
    if getattr(self, "loopahead_ancestry_from_mask", False):
        _pack_mask_ancestors[(1,)](
            self.cuda_graph_custom_mask, self.loopahead_prefix_length,
            self.loopahead_ancestors, self.loopahead_ancestor_cumsum,
            width, triton.next_power_of_2(width),
            num_warps=4 if width <= 32 else 8,
        )
    _build_decode_tree_indices[(width,)](
        self.req_to_token,
        batch.req_pool_indices,
        self.loopahead_prefix_length,
        batch.out_cache_loc,
        self.loopahead_ancestors,
        self.loopahead_ancestor_cumsum,
        self.kv_indptr,
        self.cuda_graph_kv_indices,
        batch.seq_lens,
        width,
        self.req_to_token.stride(0),
        256,
        triton.next_power_of_2(width),
    )
    self.get_num_kv_splits(self.cuda_graph_num_kv_splits[:width], batch.seq_lens)


def configure_decode_tree_attention(
    attn, width: int, *, prefix_seed: int, page_size: int, ancestry_from_mask: bool = False
):
    """Give a private Triton backend fixed-width DECODE graph scratch buffers.

    The caller already made a shallow backend copy. Only mutable metadata
    buffers are replaced; model weights and the shared physical KV pool stay
    shared. Supports Ouro/Raven page-size-one, non-SWA backends; Raven can
    derive ancestry directly from its existing GPU mask.
    """
    if attn.sliding_window_size is not None and attn.sliding_window_size > 0:
        raise ValueError("decode-style LOOPAHEAD tree attention does not support sliding-window KV")
    if page_size != 1:
        raise ValueError("decode-style LOOPAHEAD tree attention requires page size one")
    device = attn.device
    attn.loopahead_decode_tree_width = width
    attn.loopahead_ancestry_from_mask = ancestry_from_mask
    attn.loopahead_prefix_length = torch.full(
        (1,), prefix_seed, dtype=torch.int32, device=device
    )
    attn.loopahead_ancestors, attn.loopahead_ancestor_cumsum = causal_ancestors(
        width, device
    )
    attn.kv_indptr = torch.zeros(width + 1, dtype=torch.int32, device=device)
    # The request mapping bounds prefix length; every query adds at most width
    # draft slots. Reserve that exact worst-case flattened decode list.
    attn.cuda_graph_kv_indices = torch.zeros(
        width * (attn.req_to_token.shape[1] + width),
        dtype=torch.int64,
        device=device,
    )
    attn.cuda_graph_attn_logits = torch.zeros(
        (width, attn.num_head, attn.max_kv_splits, attn.v_head_dim),
        dtype=torch.float32,
        device=device,
    )
    attn.cuda_graph_attn_lse = torch.zeros(
        (width, attn.num_head, attn.max_kv_splits),
        dtype=torch.float32,
        device=device,
    )
    attn.cuda_graph_num_kv_splits = torch.full(
        (width,), attn.max_kv_splits, dtype=torch.int32, device=device
    )
    attn.init_forward_metadata_out_graph = MethodType(_init_decode_tree_metadata, attn)
    return attn
