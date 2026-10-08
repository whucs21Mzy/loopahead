import os
from types import SimpleNamespace as NS

import pytest
import torch
import torch.nn.functional as F

from sglang_recurrent.modeling.olmo_silu import install_olmo_silu, olmo_silu_mul


def test_default_is_off_and_cpu_fallback_preserves_native(monkeypatch):
    monkeypatch.delenv('LOOPSPEC_OLMO_FUSED_SILU', raising=False)
    native = lambda x: F.silu(x[:,:x.shape[1]//2]) * x[:,x.shape[1]//2:]
    module = NS(_forward_method=native)
    install_olmo_silu(module)
    assert module._forward_method is native
    monkeypatch.setenv('LOOPSPEC_OLMO_FUSED_SILU', 'division')
    install_olmo_silu(module)
    x = torch.randn(3,8)
    torch.testing.assert_close(module._forward_method(x), native(x), rtol=0, atol=0)


gpu = pytest.mark.skipif(os.environ.get('RUN_SAMPLING_GPU_TESTS') != '1',
                        reason='explicit host GPU opt-in required')


@gpu
@pytest.mark.parametrize('formula', ['division','reciprocal'])
def test_all_finite_BF16_activation_values_and_native_narrow_multiply(formula):
    gate = torch.arange(65536, device='cuda', dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    gate = gate[torch.isfinite(gate)].reshape(1,-1)
    # Gate enumerates every finite BF16 bit pattern, including subnormals,
    # extreme magnitudes and signed zero. A unit up isolates activation.
    up = torch.ones_like(gate)
    x = torch.cat((gate,up),dim=-1)
    expected = F.silu(gate) * up
    actual = olmo_silu_mul(x,formula=formula)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@gpu
@pytest.mark.parametrize('rows', [1,8,16,24,32])
@pytest.mark.parametrize('formula', ['division','reciprocal'])
def test_actual_intermediate_width_paired_layout_and_strided_rows(rows,formula):
    gen = torch.Generator(device='cuda').manual_seed(2026)
    base = torch.randn(rows*2,16384,device='cuda',dtype=torch.bfloat16,generator=gen)*3
    x = base[::2]
    expected = F.silu(x[:,:8192]) * x[:,8192:]
    torch.testing.assert_close(olmo_silu_mul(x,formula=formula), expected,
                              rtol=0, atol=0, equal_nan=True)
