"""Opt-in kernels measured on real Ouro joint widths; no padded/pruned rows.

These retain the real-valued projections, but split-K changes floating-point
association. Default off. Keep a native fallback outside the measured widths,
and preserve module/parameter/weight-loader identities.
"""
import os
from types import MethodType

import torch

from .skinny_gemm import skinny_linear


def install_ouro_projection(module, kind):
    policy = os.environ.get('LOOPSPEC_OURO_PROJECTION_KERNEL', 'off')
    if policy not in ('off', 'qkv', 'qo', 'balanced'):
        raise ValueError('Ouro projection policy must be off/qkv/qo/balanced')
    enabled = {'off': (), 'qkv': ('qkv',), 'qo': ('qkv', 'o'),
               'balanced': ('qkv', 'o', 'down')}[policy]
    if kind not in enabled: return module
    single_pass_flag = os.environ.get('LOOPSPEC_OURO_QKV_SINGLE_PASS', '1')
    if single_pass_flag not in ('0', '1'):
        raise ValueError('Ouro QKV single pass must be 0/1')
    single_pass = single_pass_flag == '1'
    if (getattr(module, 'tp_size', None) != 1 or module.bias is not None
            or type(module.quant_method).__name__ != 'UnquantizedLinearMethod'):
        raise ValueError('Ouro projection kernels support unquantized TP1 without bias')
    original = module.forward
    def forward(self, x, *args, **kwargs):
        if (not args and not kwargs and x.ndim == 2 and 17 <= x.shape[0] <= 32
                and x.is_cuda and x.dtype == self.weight.dtype == torch.bfloat16
                and x.device == self.weight.device and x.shape[1] == self.weight.shape[1]
                and x.is_contiguous() and self.weight.is_contiguous()):
            return skinny_linear(x, self.weight, splits=1 if kind=='qkv' else 4,
                                 single_pass=single_pass), None
        return original(x, *args, **kwargs)
    module.forward = MethodType(forward, module)
    return module
