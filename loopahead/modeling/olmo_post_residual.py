"""Optional OLMo post-RMSNorm/residual fusion with BOTH narrow casts intact.

Keep the existing deterministic FP32 square/mean kernels. The last norm
kernel narrows the weighted norm to BF16 BEFORE adding the BF16 residual,
then narrows again. This is not the usual pre-norm fused residual operation.
"""
import torch
import triton
import triton.language as tl

from .raven_norm import _raven_square_kernel


@triton.jit
def _post_residual(X, W, V, R, Y, N: tl.constexpr, SX: tl.constexpr,
                   SR: tl.constexpr, EPS: tl.constexpr,
                   RESIDUAL_FIRST: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    variance = tl.load(V + row)
    inverse = tl.rsqrt(variance + EPS)
    for start in range(0, N, BLOCK):
        cols = start + offsets
        values = tl.load(X + row * SX + cols, cols < N, 0).to(tl.float32)
        # Released norm narrows BEFORE the trained weight multiply.
        normalized = (values * inverse).to(X.dtype.element_ty).to(tl.float32)
        weight = tl.load(W + cols, cols < N, 0).to(tl.float32)
        # Native norm writes BF16; do NOT postpone this rounding to the sum.
        norm = (weight * normalized).to(X.dtype.element_ty).to(tl.float32)
        residual = tl.load(R + row * SR + cols, cols < N, 0).to(tl.float32)
        value = residual + norm if RESIDUAL_FIRST else norm + residual
        tl.store(Y + row * N + cols, value, cols < N)


def supported(x, residual, weight):
    return (x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2
            and residual.device == x.device and residual.dtype == x.dtype
            and residual.shape == x.shape and x.stride(1) == residual.stride(1) == 1
            and weight.device == x.device and weight.dtype == x.dtype
            and weight.shape == (x.shape[1],) and weight.is_contiguous()
            and x.shape[1] > 0)


def olmo_post_rms_residual(x, residual, weight, eps, *, residual_first=False):
    if not supported(x, residual, weight):
        raise ValueError('OLMo post-residual needs matching CUDA BF16 rows and norm weight')
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    if x.shape[0]:
        from sglang.srt.batch_invariant_ops.batch_invariant_ops import mean_dim
        squares = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        _raven_square_kernel[(triton.cdiv(x.numel(), 1024),)](
            x, squares, x.shape[1], x.shape[0], x.stride(0),
            BLOCK=1024, enable_fp_fusion=False)
        variance = mean_dim(squares, -1, True)
        _post_residual[(x.shape[0],)](x, weight, variance, residual, out,
            x.shape[1], x.stride(0), residual.stride(0), float(eps), residual_first,
            BLOCK=1024, num_warps=4, enable_fp_fusion=False)
    return out


def post_norm_and_residual(norm, x, residual, *, residual_first=False):
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    if (is_batch_invariant_mode_enabled() and supported(x, residual, norm.weight)
            and norm.cast_x_before_out_mul and norm.variance_size_override is None
            and norm.override_orig_dtype is None and x.shape[1] == norm.hidden_size):
        return olmo_post_rms_residual(x, residual, norm.weight, norm.variance_epsilon,
                                      residual_first=residual_first)
    actual = norm(x)
    return residual + actual if residual_first else actual + residual
