"""GPU-side greedy path selection for a small LOOPAHEAD q1 verification tree.

The target model already evaluates all tree nodes on the GPU.  This kernel
keeps the path decision there too, returning only a bounded node-index path,
its length, and the last node's next-token prediction to the host scheduler.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .draft_tree import DraftTree


@triton.jit
def _select_greedy_path_kernel(
    predictions,
    tokens,
    paths,
    path_lengths,
    output,
    num_paths: tl.constexpr,
    path_width: tl.constexpr,
    max_accept: tl.constexpr,
    path_block: tl.constexpr,
):
    path_ids = tl.arange(0, path_block)
    in_bounds = path_ids < num_paths
    accepted = tl.where(in_bounds, 1, 0)
    matching = in_bounds
    for depth in range(1, path_width):
        present = in_bounds & (tl.load(path_lengths + path_ids, mask=in_bounds, other=0) > depth)
        parent = tl.load(paths + path_ids * path_width + depth - 1, mask=present, other=0)
        child = tl.load(paths + path_ids * path_width + depth, mask=present, other=0)
        predicted = tl.load(predictions + parent, mask=present, other=-1)
        candidate = tl.load(tokens + child, mask=present, other=-2)
        matching = matching & present & (predicted == candidate)
        accepted += matching.to(tl.int32)

    best_length = tl.max(accepted, 0)
    best_path = tl.min(
        tl.where(in_bounds & (accepted == best_length), path_ids, 2147483647), 0
    )
    clipped_length = tl.minimum(best_length, max_accept)
    tl.store(output, clipped_length)
    for depth in range(max_accept):
        node = tl.load(
            paths + best_path * path_width + depth,
            mask=depth < clipped_length,
            other=-1,
        )
        tl.store(output + 1 + depth, node)
    last_node = tl.load(paths + best_path * path_width + clipped_length - 1)
    tl.store(output + 1 + max_accept, tl.load(predictions + last_node))


def greedy_path_metadata(tree: DraftTree) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack LOOPAHEAD retrieval paths without changing their tie-breaking order."""
    width = max(map(len, tree.paths))
    paths = torch.full((len(tree.paths), width), -1, dtype=torch.int32)
    lengths = torch.empty(len(tree.paths), dtype=torch.int32)
    for index, path in enumerate(tree.paths):
        paths[index, : len(path)] = torch.tensor(path, dtype=torch.int32)
        lengths[index] = len(path)
    return paths, lengths


def select_greedy_path_gpu(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    paths: torch.Tensor,
    path_lengths: torch.Tensor,
    max_accept: int,
) -> torch.Tensor:
    """Return CUDA int32 [length, accepted node indices..., next token]."""
    if not logits.is_cuda or not tokens.is_cuda or not paths.is_cuda or not path_lengths.is_cuda:
        raise ValueError("greedy q1 path selection requires CUDA tensors")
    if logits.ndim != 2 or tokens.ndim != 1 or paths.ndim != 2:
        raise ValueError("invalid q1 tree tensor shapes")
    if not 1 <= max_accept <= paths.shape[1]:
        raise ValueError("max_accept must fit the tree path width")
    if paths.shape[0] != path_lengths.numel() or logits.shape[0] < tokens.numel():
        raise ValueError("q1 tree path metadata does not match logits")
    predictions = logits[: tokens.numel()].argmax(dim=-1).to(torch.int32)
    return select_prediction_path_gpu(predictions, tokens, paths, path_lengths, max_accept)


def select_prediction_path_gpu(predictions, tokens, paths, path_lengths, max_accept):
    """Follow one preselected (greedy OR sampled) next token per real input.

    Tree length only controls cached computation, never final acceptance.
    Sampling callers must retain each input's full proposal distribution for
    the later target p/q test. Never pick a path by target acceptance length.
    """
    if not all(x.is_cuda for x in (predictions, tokens, paths, path_lengths)):
        raise ValueError('q1 path selection requires CUDA tensors')
    if predictions.ndim != 1 or predictions.numel() != tokens.numel():
        raise ValueError('one prediction per real tree input is required')
    if not 1 <= max_accept <= paths.shape[1]:
        raise ValueError('max_accept must fit the tree path width')
    output = torch.empty(max_accept + 2, device=predictions.device, dtype=torch.int32)
    _select_greedy_path_kernel[(1,)](
        predictions, tokens, paths, path_lengths, output,
        paths.shape[0], paths.shape[1], max_accept,
        triton.next_power_of_2(paths.shape[0]),
    )
    return output
