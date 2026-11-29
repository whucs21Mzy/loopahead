"""Opt-in kernels measured on real Ouro joint widths; no padded/pruned rows.

These retain the real-valued projections, but split-K changes floating-point
association. Default off. Keep a native fallback outside the measured widths,
and preserve module/parameter/weight-loader identities.
"""
import os
from contextlib import contextmanager
from types import MethodType

import torch

from .skinny_gemm import skinny_linear


def projection_window():
    """Explicit opt-in width range; old 17..32 dispatch remains the default."""
    low = int(os.environ.get('LOOPAHEAD_OURO_PROJECTION_MIN_ROWS', '17'))
    high = int(os.environ.get('LOOPAHEAD_OURO_PROJECTION_MAX_ROWS', '32'))
    if not 1 <= low <= high <= 64:
        raise ValueError('Ouro projection row window must satisfy 1<=min<=max<=64')
    return low, high


def _projection_forward(module, original, kind, low, high, cols, single_pass=True):
    def forward(self, x, *args, **kwargs):
        if (not args and not kwargs and x.ndim == 2 and low <= x.shape[0] <= high
                and x.is_cuda and x.dtype == self.weight.dtype == torch.bfloat16
                and x.device == self.weight.device and x.shape[1] == self.weight.shape[1]
                and x.is_contiguous() and self.weight.is_contiguous()):
            return skinny_linear(x, self.weight, splits=1 if kind=='qkv' else 4,
                                 block_cols=cols, single_pass=single_pass), None
        return original(x, *args, **kwargs)
    return MethodType(forward, module)


def install_ouro_projection(module, kind):
    policy = os.environ.get('LOOPAHEAD_OURO_PROJECTION_KERNEL', 'off')
    if policy not in ('off', 'qkv', 'qo', 'balanced'):
        raise ValueError('Ouro projection policy must be off/qkv/qo/balanced')
    enabled = {'off': (), 'qkv': ('qkv',), 'qo': ('qkv', 'o'),
               'balanced': ('qkv', 'o', 'down')}[policy]
    if kind not in enabled: return module
    single_pass_flag = os.environ.get('LOOPAHEAD_OURO_QKV_SINGLE_PASS', '1')
    if single_pass_flag not in ('0', '1'):
        raise ValueError('Ouro QKV single pass must be 0/1')
    single_pass = single_pass_flag == '1'
    if (getattr(module, 'tp_size', None) != 1 or module.bias is not None
            or type(module.quant_method).__name__ != 'UnquantizedLinearMethod'):
        raise ValueError('Ouro projection kernels support unquantized TP1 without bias')
    low, high = projection_window()
    cols = int(os.environ.get('LOOPAHEAD_OURO_PROJECTION_BLOCK_COLS', '128'))
    if cols not in (64, 128):
        raise ValueError('Ouro projection columns must be 64 or 128')
    module.forward = _projection_forward(module, module.forward, kind, low, high, cols, single_pass)
    return module


@contextmanager
def projection_dispatch(blocks, policy, *, low=1, high=16, cols=128):
    """Fixed-state diagnostic override, never installed in a serving profile."""
    kinds = {'native': (), 'qkv': ('qkv',), 'qo': ('qkv', 'o'),
             'balanced': ('qkv', 'o', 'down')}
    if policy not in kinds or not 1 <= low <= high <= 64 or cols not in (64, 128):
        raise ValueError('unknown projection diagnostic policy/window/tile')
    originals = []
    try:
        for block in blocks:
            for kind, module in (('qkv', block.self_attn.qkv_proj),
                    ('o', block.self_attn.o_proj), ('down', block.mlp.down_proj)):
                if kind not in kinds[policy]:
                    continue
                if (module.tp_size != 1 or module.bias is not None
                        or type(module.quant_method).__name__ != 'UnquantizedLinearMethod'):
                    raise ValueError('projection diagnostic requires unquantized TP1')
                originals.append((module, module.forward))
                module.forward = _projection_forward(module, module.forward, kind, low, high, cols)
        yield
    finally:
        for module, original in originals:
            module.forward = original
