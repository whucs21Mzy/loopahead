"""Experimental row-count-invariant BF16/FP16 projection for small batches.

Each output row has the same K tiles, reduction tree, and accumulation order
regardless of how many other rows are in the launch. Unlike padding a GEMM to
a fixed batch width, the grid covers only the rows that actually exist.
"""

from __future__ import annotations

from types import MethodType

import torch
import triton
import triton.language as tl
from torch import nn


@triton.jit
def _stable_projection_kernel(
    x_ptr, w_ptr, y_ptr,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    X_ROW: tl.constexpr, X_COL: tl.constexpr,
    W_ROW: tl.constexpr, W_COL: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    local_k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for tile in range(tl.cdiv(K, BK)):
        ks = tile * BK + local_k
        x = tl.load(
            x_ptr + rows[:, None] * X_ROW + ks[None, :] * X_COL,
            mask=(rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        ).to(tl.float32)
        w = tl.load(
            w_ptr + cols[:, None] * W_ROW + ks[None, :] * W_COL,
            mask=(cols[:, None] < N) & (ks[None, :] < K),
            other=0,
        ).to(tl.float32)
        # BM is fixed; changing M only changes the number of independent
        # programs, never this row's reduction order.
        acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)
    tl.store(
        y_ptr + rows[:, None] * N + cols[None, :], acc,
        mask=(rows[:, None] < M) & (cols[None, :] < N),
    )


def stable_projection(
    x: torch.Tensor, weight: torch.Tensor, *,
    block_rows: int | None = None, block_cols: int = 16, block_k: int = 256,
) -> torch.Tensor:
    """Compute `x @ weight.T` without padded batch rows.

    This is intentionally limited to the unquantized, single-GPU Ouro
    experiment. The weight reduction uses FP32 and thus defines a *new*
    numerical target; both normal and speculative graphs must use it.
    """
    if (
        x.ndim != 2 or weight.ndim != 2 or not x.is_cuda
        or x.device != weight.device or x.shape[1] != weight.shape[1]
        or x.dtype not in (torch.bfloat16, torch.float16)
        or weight.dtype != x.dtype
    ):
        raise ValueError("stable projection needs matching CUDA BF16/FP16 matrices")
    rows, inner = x.shape
    out_features = weight.shape[0]
    if block_rows is None:
        # On Ampere the one-row tile is faster for singleton DECODE. Its
        # reduction is bit-identical to the two-row tile in the probe suite.
        block_rows = 1 if rows == 1 else 2
    result = torch.empty((rows, out_features), device=x.device, dtype=x.dtype)
    if rows:
        _stable_projection_kernel[(
            triton.cdiv(rows, block_rows), triton.cdiv(out_features, block_cols),
        )](
            x, weight, result,
            rows, out_features, inner,
            *x.stride(), *weight.stride(),
            block_rows, block_cols, block_k,
            num_warps=4,
        )
    return result


def use_stable_projection(module: nn.Module) -> None:
    """Opt a supported SGLang RowParallelLinear into the experimental kernel."""
    weight = getattr(module, "weight", None)
    if (
        getattr(module, "tp_size", None) != 1
        or getattr(module, "bias", None) is not None
        or getattr(module, "skip_bias_add", False)
        or not isinstance(weight, torch.Tensor)
        or weight.ndim != 2
        or weight.dtype not in (torch.bfloat16, torch.float16)
    ):
        raise ValueError("stable projection supports only unquantized TP=1 without bias")

    original_forward = module.forward

    def stable_forward(self, hidden: torch.Tensor, *args, **kwargs):
        if hidden.ndim != 2 or hidden.shape[1] != self.weight.shape[1]:
            return original_forward(hidden, *args, **kwargs)
        return stable_projection(hidden, self.weight), None

    module.forward = MethodType(stable_forward, module)
