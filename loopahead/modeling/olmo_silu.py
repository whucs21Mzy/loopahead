"""Opt-in OLMo SiLU/multiply, retaining the narrow activation boundary.

Use libdevice exp, not approximate exp2. The intermediate SiLU output is
cast to BF16 BEFORE the multiply as in the released/native MLP. Adoption
requires exhaustive finite-BF16 activation checks and actual model controls.
"""
import os

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _silu_mul(X, OUT, TOTAL: tl.constexpr, D: tl.constexpr, STRIDE: tl.constexpr,
              RECIPROCAL: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = idx // D, idx % D
    gate = tl.load(X + row * STRIDE + col, idx < TOTAL, 0).to(tl.float32)
    up = tl.load(X + row * STRIDE + D + col, idx < TOTAL, 0).to(tl.float32)
    denominator = 1. + libdevice.exp(-gate)
    value = gate * (1. / denominator) if RECIPROCAL else gate / denominator
    narrow = value.to(X.dtype.element_ty).to(tl.float32)
    tl.store(OUT + idx, narrow * up, idx < TOTAL)


def supported(x):
    return (x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2
            and x.shape[1] % 2 == 0 and x.stride(1) == 1)


def olmo_silu_mul(x, *, formula='division'):
    if formula not in ('division', 'reciprocal') or not supported(x):
        raise ValueError('OLMo SiLU needs paired CUDA BF16 rows and a valid formula')
    out = torch.empty((x.shape[0], x.shape[1]//2), dtype=x.dtype, device=x.device)
    if out.numel():
        _silu_mul[(triton.cdiv(out.numel(), 256),)](x, out, out.numel(), out.shape[1],
            x.stride(0), formula == 'reciprocal', 256, num_warps=4, enable_fp_fusion=False)
    return out


def install_olmo_silu(module):
    flag = os.environ.get('LOOPAHEAD_OLMO_FUSED_SILU', 'off')
    if flag not in ('off', 'division', 'reciprocal'):
        raise ValueError('OLMo fused SiLU must be off/division/reciprocal')
    if flag == 'off':
        return module
    original = module._forward_method
    def forward(x):
        return olmo_silu_mul(x, formula=flag) if supported(x) else original(x)
    module._forward_method = forward
    return module
