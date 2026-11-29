"""Ouro SiLU/multiply fusion with native narrow intermediate rounding.

The activation is rounded to the input dtype before multiplication, just as
PyTorch ``F.silu(gate) * up`` does. This is not a claim of bitwise agreement
with every libdevice exponential; measure it on real operands before adoption.
"""
import torch
import triton
import triton.language as tl
import os


@triton.jit
def _silu_mul(X, Y, TOTAL: tl.constexpr, D: tl.constexpr, STRIDE: tl.constexpr,
              BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = idx // D, idx % D
    gate = tl.load(X + row * STRIDE + col, idx < TOTAL, 0).to(tl.float32)
    up = tl.load(X + row * STRIDE + D + col, idx < TOTAL, 0).to(tl.float32)
    activated = (gate / (1. + tl.exp(-gate))).to(X.dtype.element_ty).to(tl.float32)
    tl.store(Y + idx, activated * up, idx < TOTAL)


def ouro_silu_mul(x):
    if (x.ndim != 2 or not x.is_cuda or x.shape[1] % 2 or x.stride(1) != 1
            or x.dtype not in (torch.bfloat16, torch.float16)):
        raise ValueError('Ouro SiLU fusion requires CUDA BF16/FP16 paired rows')
    out = torch.empty((x.shape[0], x.shape[1] // 2), dtype=x.dtype, device=x.device)
    if out.numel():
        _silu_mul[(triton.cdiv(out.numel(), 256),)](x, out, out.numel(), out.shape[1],
            x.stride(0), BLOCK=256, num_warps=4, enable_fp_fusion=False)
    return out


def install_ouro_silu(module):
    # Normal-EOS cross-GPU controls retained output IDs and measured a small
    # consistent gain. Explicit 0 and unsupported inputs keep native dispatch.
    flag = os.environ.get('LOOPAHEAD_OURO_FUSED_SILU', '1')
    if flag not in ('0', '1'): raise ValueError('Ouro fused SiLU flag must be 0/1')
    if flag == '0': return module
    original = module._forward_method
    def forward(x):
        if (x.is_cuda and x.ndim == 2 and x.shape[1] % 2 == 0 and x.stride(1) == 1
                and x.dtype in (torch.bfloat16, torch.float16)):
            return ouro_silu_mul(x)
        return original(x)
    module._forward_method = forward
    return module
