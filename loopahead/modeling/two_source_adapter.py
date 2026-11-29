"""Exact small invariant adapter GEMM without materializing [hidden, injected].

The original K=64 tile traversal and FP32 accumulator are retained, including
tiles straddling the split (Huginn H=5280 is not divisible by 64). This is NOT
a cached injected projection or two separately rounded matrix products.
"""
import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


def adapter_shapes(hidden_shape, injected_shape, weight_shape):
    """Validate dimensions on the CPU, without inspecting tensor contents."""
    if (len(hidden_shape) != 2 or tuple(hidden_shape) != tuple(injected_shape)
            or len(weight_shape) != 2 or not 1 <= hidden_shape[0] <= 64
            or hidden_shape[1] < 1 or weight_shape[0] < 1
            or weight_shape[1] != 2 * hidden_shape[1]):
        raise ValueError('two-source adapter requires M=1..64 and matching H/H/Nx2H shapes')
    return hidden_shape[0], hidden_shape[1], weight_shape[0]


@triton.jit
def _two_source_kernel(hidden_ptr, injected_ptr, weight_ptr, output_ptr, bias_ptr,
                       M, N, H: tl.constexpr, HS0, HS1, IS0, IS1, WS0, WS1,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                       GROUP_M: tl.constexpr, SMS: tl.constexpr,
                       H_LARGE: tl.constexpr, I_LARGE: tl.constexpr,
                       W_LARGE: tl.constexpr, HAS_BIAS: tl.constexpr):
    # Same persistent tile ordering as SGLang matmul_kernel_persistent.
    start = tl.program_id(0)
    num_m, num_n = tl.cdiv(M, BM), tl.cdiv(N, BN)
    group_tiles = GROUP_M * num_n
    k_local = tl.arange(0, BK)
    for tile in tl.range(start, num_m * num_n, SMS, flatten=True):
        group = tile // group_tiles
        first_m = group * GROUP_M
        group_size = min(num_m - first_m, GROUP_M)
        pid_m = first_m + tile % group_size
        pid_n = tile % group_tiles // group_size
        rows = pid_m * BM + tl.arange(0, BM)
        columns = pid_n * BN + tl.arange(0, BN)
        if H_LARGE or I_LARGE:
            rows = rows.to(tl.int64)
        if W_LARGE:
            columns = columns.to(tl.int64)
        # Match the reference's row/column wrap for unused tile lanes.
        rows = tl.where(rows < M, rows, 0)
        columns = tl.where(columns < N, columns, 0)
        rows = tl.max_contiguous(tl.multiple_of(rows, BM), BM)
        columns = tl.max_contiguous(tl.multiple_of(columns, BN), BN)
        accumulator = tl.zeros((BM, BN), tl.float32)
        # Preserve one accumulator and the original K traversal. Only the
        # boundary tile needs two sources; full tiles use a single load, so
        # removing cat does not introduce masked-load overhead on every tile.
        for ki in range(H // BK):
            if H_LARGE or I_LARGE or W_LARGE:
                k = ki * BK + k_local.to(tl.int64)
            else:
                k = ki * BK + k_local
            a = tl.load(hidden_ptr + rows[:, None] * HS0 + k[None, :] * HS1)
            b = tl.load(weight_ptr + columns[None, :] * WS0 + k[:, None] * WS1)
            accumulator = tl.dot(a, b, accumulator)
        if H % BK:
            k = (H // BK) * BK + k_local
            if H_LARGE or I_LARGE or W_LARGE:
                k = k.to(tl.int64)
            left = tl.load(hidden_ptr + rows[:, None] * HS0 + k[None, :] * HS1,
                           mask=k[None, :] < H, other=0)
            right = tl.load(injected_ptr + rows[:, None] * IS0 + (k[None, :] - H) * IS1,
                            mask=(k[None, :] >= H) & (k[None, :] < 2 * H), other=0)
            a = tl.where(k[None, :] < H, left, right)
            b = tl.load(weight_ptr + columns[None, :] * WS0 + k[:, None] * WS1,
                        mask=k[:, None] < 2 * H, other=0)
            accumulator = tl.dot(a, b, accumulator)
        for ki in range(tl.cdiv(H, BK), tl.cdiv(2 * H, BK)):
            if H_LARGE or I_LARGE or W_LARGE:
                k = ki * BK + k_local.to(tl.int64)
            else:
                k = ki * BK + k_local
            a = tl.load(injected_ptr + rows[:, None] * IS0 + (k[None, :] - H) * IS1,
                        mask=k[None, :] < 2 * H, other=0)
            b = tl.load(weight_ptr + columns[None, :] * WS0 + k[:, None] * WS1,
                        mask=k_local[:, None] < 2 * H - ki * BK, other=0)
            accumulator = tl.dot(a, b, accumulator)
        out_rows = pid_m * BM + tl.arange(0, BM)
        out_columns = pid_n * BN + tl.arange(0, BN)
        if HAS_BIAS:
            bias = tl.load(bias_ptr + out_columns, mask=out_columns < N, other=0).to(tl.float32)
            accumulator += bias
        output = accumulator.to(tl.bfloat16)
        tl.store(output_ptr + out_rows[:, None] * N + out_columns[None, :], output,
                 mask=(out_rows[:, None] < M) & (out_columns[None, :] < N))


def two_source_adapter(hidden, injected, weight, bias=None, *, block_rows=16):
    """Compute the exact canonical BF16 small-GEMM adapter without a cat."""
    from sglang.srt.utils.common import get_device_core_count
    m, h, n = adapter_shapes(hidden.shape, injected.shape, weight.shape)
    if (hidden.dtype != torch.bfloat16 or injected.dtype != hidden.dtype
            or weight.dtype != hidden.dtype or not hidden.is_cuda
            or injected.device != hidden.device or weight.device != hidden.device
            or any(stride <= 0 for tensor in (hidden, injected, weight) for stride in tensor.stride())
            or (bias is not None and (bias.shape != (n,) or bias.dtype != hidden.dtype
                                     or bias.device != hidden.device or not bias.is_contiguous()))):
        raise ValueError('two-source adapter requires matching CUDA BF16 matrices and bias')
    if block_rows not in (16, 32):
        raise ValueError('two-source adapter M tile must be 16 or 32')
    result = torch.empty((m, n), dtype=hidden.dtype, device=hidden.device)
    from .invariant_gemm import record_projection_launch
    record_projection_launch('two_source_adapter', m, 2*h, n, block_rows)
    sms = get_device_core_count()
    grid = (min(sms, triton.cdiv(m, block_rows) * triton.cdiv(n, 128)),)
    _two_source_kernel[grid](hidden, injected, weight, result,
        bias if bias is not None else hidden, m, n, h,
        *hidden.stride(), *injected.stride(), *weight.stride(),
        block_rows, 128, 64, 8, sms, hidden.numel() > 2**31,
        injected.numel() > 2**31, weight.numel() > 2**31, bias is not None,
        num_stages=3, num_warps=4)
    return result


def adapter_policy_supported(adapter, *, invariant_enabled, canonical_gemm_active):
    """Never bypass TP, quantization, bias-return, LoRA, or a different target."""
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    return (invariant_enabled and canonical_gemm_active
            and getattr(adapter, 'tp_size', None) == 1
            and getattr(adapter, 'quant_config', None) is None
            and type(getattr(adapter, 'quant_method', None)) is UnquantizedLinearMethod
            and not getattr(adapter, 'skip_bias_add', False)
            and isinstance(getattr(adapter, 'weight', None), torch.Tensor))


def try_two_source_adapter(adapter, hidden, injected, *, checked_shapes=None):
    """Return None for unsupported cases so Raven retains its original path.

    checked_shapes is supplied only by the separate diagnostic opt-in. Exact
    comparisons/synchronization run outside graph capture, never timing arms.
    """
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.server_args import get_global_server_args
    from . import invariant_gemm
    if (not adapter_policy_supported(adapter,
            invariant_enabled=is_batch_invariant_mode_enabled(),
            canonical_gemm_active=invariant_gemm._installed)
            or getattr(get_global_server_args(), 'enable_lora', False)
            or hidden.ndim != 2 or not 1 <= hidden.shape[0] <= 64
            or not hidden.is_cuda or hidden.dtype != torch.bfloat16
            or injected is None or injected.shape != hidden.shape
            or injected.dtype != hidden.dtype or injected.device != hidden.device
            or adapter.weight.dtype != hidden.dtype or adapter.weight.device != hidden.device
            or adapter.weight.shape != (hidden.shape[1], 2 * hidden.shape[1])):
        return None
    policy = os.environ.get('LOOPAHEAD_RAVEN_SMALL_GEMM_TILE', '16')
    if policy not in ('16', 'adaptive32'):
        return None
    tile = invariant_gemm.projection_tile(hidden.shape[0], policy)
    output = two_source_adapter(hidden, injected, adapter.weight, adapter.bias, block_rows=tile)
    key = (hidden.shape[0], hidden.shape[1], tile)
    if checked_shapes is not None and key not in checked_shapes and not torch.cuda.is_current_stream_capturing():
        reference, _ = adapter(torch.cat((hidden, injected), dim=-1))
        if not torch.equal(reference, output):
            difference = float((reference.float() - output.float()).abs().max())
            raise RuntimeError(f'two-source adapter differs from canonical adapter: max_error={difference}')
        checked_shapes.add(key)
        logger.warning('Raven two-source adapter exact check rows=%d hidden=%d tile=%d', *key)
    return output
