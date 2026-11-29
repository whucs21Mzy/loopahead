"""Opt-in small-row BF16/FP16 GEMM, with FP32 split-K accumulation.

Same real-valued linear map, not a bitwise cuBLAS target. Keep default off.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _partial(x, w, p, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
             XS: tl.constexpr, WS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
             BK: tl.constexpr, SPLITS: tl.constexpr):
    mi = tl.program_id(0) * BM + tl.arange(0, BM)
    ni = tl.program_id(1) * BN + tl.arange(0, BN)
    split = tl.program_id(2)
    ks = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    tiles = tl.cdiv(K, BK * SPLITS)
    for tile in range(tiles):
        ki = (split * tiles + tile) * BK + ks
        a = tl.load(x + mi[:, None] * XS + ki[None, :],
                    mask=(mi[:, None] < M) & (ki[None, :] < K), other=0)
        b = tl.load(w + ni[None, :] * WS + ki[:, None],
                    mask=(ni[None, :] < N) & (ki[:, None] < K), other=0)
        acc += tl.dot(a, b)
    tl.store(p + split * M * N + mi[:, None] * N + ni[None, :], acc,
             mask=(mi[:, None] < M) & (ni[None, :] < N))


@triton.jit
def _reduce(p, bias, out, TOTAL: tl.constexpr, N: tl.constexpr,
            SPLITS: tl.constexpr, BIAS: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    splits = tl.arange(0, SPLITS)
    values = tl.load(p + splits[:, None] * TOTAL + index[None, :],
                     mask=index[None, :] < TOTAL, other=0)
    value = tl.sum(values, axis=0)
    if BIAS:
        value += tl.load(bias + index % N, mask=index < TOTAL, other=0).to(tl.float32)
    tl.store(out + index, value, mask=index < TOTAL)


def skinny_linear(x, weight, bias=None, *, splits=8, block_cols=128, block_k=64,
                  single_pass=True):
    if (x.ndim != 2 or weight.ndim != 2 or not x.is_cuda or x.device != weight.device
            or x.dtype not in (torch.bfloat16, torch.float16) or x.dtype != weight.dtype
            or x.shape[1] != weight.shape[1] or not x.is_contiguous() or not weight.is_contiguous()
            or splits not in (1, 2, 4, 8, 16)):
        raise ValueError('skinny GEMM requires contiguous matching CUDA BF16/FP16 matrices')
    m, k = x.shape
    n = weight.shape[0]
    if bias is not None and (bias.shape != (n,) or bias.device != x.device):
        raise ValueError('skinny GEMM bias shape/device mismatch')
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if m == 0 or n == 0:
        return output
    if splits == 1 and bias is None and single_pass:
        # Same dot/accumulation tiles, but narrow directly from the FP32
        # accumulator. No FP32 scratch tensor and no one-element reduction.
        _partial[(triton.cdiv(m, 16), triton.cdiv(n, block_cols), 1)](
            x, weight, output, m, n, k, x.stride(0), weight.stride(0),
            16, block_cols, block_k, 1, num_warps=4)
        return output
    partial = torch.empty((splits, m, n), device=x.device, dtype=torch.float32)
    _partial[(triton.cdiv(m, 16), triton.cdiv(n, block_cols), splits)](
        x, weight, partial, m, n, k, x.stride(0), weight.stride(0),
        16, block_cols, block_k, splits, num_warps=4)
    _reduce[(triton.cdiv(m * n, 256),)](partial, bias, output, m * n, n,
                                     splits, bias is not None, 256, num_warps=4)
    return output
