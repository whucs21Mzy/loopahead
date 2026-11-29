"""Opt-in small-M launch of SGLang's batch-invariant GEMM kernel.

The K/N tiles and accumulation order are unchanged. The M tile shrinks from
128 to 16 (optionally 32 for 17..32 rows); inputs are never padded. This is a
canonical deterministic target, not a bitwise cuBLAS replacement.
"""
import os
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import torch
import triton

_installed = False
_tile_override = ContextVar('joint_projection_tile_override', default=None)
_launch_audit = ContextVar('joint_projection_launch_audit', default=None)


def projection_tile(rows, policy):
    """Shared GEMM/adapter policy, with a capture-only diagnostic override.

    The override is resolved when Python launches/captures kernels, NOT when a
    graph replays. It does not alter the installed production policy or env.
    """
    if policy not in ('16', 'adaptive32'):
        raise ValueError('small GEMM tile policy must be 16/adaptive32')
    forced = _tile_override.get()
    return forced if forced is not None else (32 if policy == 'adaptive32' and 16 < rows <= 32 else 16)


@contextmanager
def projection_tile_override(block_rows):
    """Force one private capture's tile; nesting/errors always restore policy."""
    if type(block_rows) is not int or block_rows not in (16, 32):
        raise ValueError('projection override requires tile 16 or 32')
    token = _tile_override.set(block_rows)
    try:
        yield
    finally:
        _tile_override.reset(token)


@contextmanager
def projection_launch_audit():
    """Record actual projection launches during capture, outside GPU timing."""
    audit = Counter()
    token = _launch_audit.set(audit)
    try:
        yield audit
    finally:
        _launch_audit.reset(token)


def record_projection_launch(family, rows, inner, columns, tile):
    audit = _launch_audit.get()
    if audit is not None:
        audit[family, rows, inner, columns, tile] += 1


def small_invariant_mm(a, b, bias=None, *, block_rows=16):
    from sglang.srt.batch_invariant_ops.batch_invariant_ops import matmul_kernel_persistent
    from sglang.srt.utils.common import get_device_core_count

    if (a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]
            or a.dtype != torch.bfloat16 or a.dtype != b.dtype
            or not a.is_cuda or a.device != b.device
            or (bias is not None and (bias.shape != (b.shape[1],)
                                      or bias.dtype != a.dtype or bias.device != a.device
                                      or not bias.is_contiguous()))):
        raise ValueError("small invariant GEMM requires matching CUDA BF16 matrices")
    if block_rows not in (16, 32):
        raise ValueError('small invariant GEMM row tile must be 16 or 32')
    m, k = a.shape
    n = b.shape[1]
    record_projection_launch('gemm', m, k, n, block_rows)
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    if m and n:
        sms = get_device_core_count()
        grid = (min(sms, triton.cdiv(m, block_rows) * triton.cdiv(n, 128)),)
        matmul_kernel_persistent[grid](
            a, b, out, bias, m, n, k, *a.stride(), *b.stride(), *out.stride(),
            BLOCK_SIZE_M=block_rows, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64,
            GROUP_SIZE_M=8, NUM_SMS=sms, A_LARGE=a.numel() > 2**31,
            B_LARGE=b.numel() > 2**31, C_LARGE=out.numel() > 2**31,
            HAS_BIAS=bias is not None, num_stages=3, num_warps=4,
        )
    return out


def install_small_invariant_gemm():
    """Patch only deterministic BF16 small batches, identically in all arms.

    Ordinary cuBLAS and unsupported dtypes/shapes keep their original path.
    The numerical target still requires SGLang deterministic inference.
    """
    global _installed
    if _installed:
        return
    from sglang.srt.batch_invariant_ops import batch_invariant_ops as ops
    original = ops._matmul_persistent_triton
    policy = os.environ.get('LOOPAHEAD_RAVEN_SMALL_GEMM_TILE', '16')
    if policy not in ('16', 'adaptive32'):
        raise ValueError('small GEMM tile policy must be 16/adaptive32')

    def dispatch(a, b, bias=None):
        if (a.ndim == b.ndim == 2 and a.dtype == b.dtype == torch.bfloat16
                and 1 <= a.shape[0] <= 64 and a.is_cuda and a.device == b.device
                and (bias is None or (bias.is_contiguous() and bias.dtype == a.dtype))):
            tile = projection_tile(a.shape[0], policy)
            return small_invariant_mm(a, b, bias, block_rows=tile)
        return original(a, b, bias)

    ops._matmul_persistent_triton = dispatch
    _installed = True
