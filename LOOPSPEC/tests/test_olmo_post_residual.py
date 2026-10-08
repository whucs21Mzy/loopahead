import os
from types import SimpleNamespace as NS

import pytest
import torch

from sglang_recurrent.modeling.olmo_post_residual import (
    olmo_post_rms_residual, post_norm_and_residual)


def test_cpu_rejected_and_wrapper_falls_back(monkeypatch):
    from sglang.srt import batch_invariant_ops
    monkeypatch.setattr(batch_invariant_ops, 'is_batch_invariant_mode_enabled', lambda: False)
    x, residual = torch.randn(3, 7), torch.randn(3, 7)
    norm = lambda value: value * 2
    with pytest.raises(ValueError, match='CUDA BF16'):
        olmo_post_rms_residual(x, residual, torch.ones(7), 1e-5)
    for order in (False, True):
        torch.testing.assert_close(post_norm_and_residual(norm, x, residual,
            residual_first=order), x * 2 + residual, rtol=0, atol=0)


gpu = pytest.mark.skipif(os.environ.get('RUN_SAMPLING_GPU_TESTS') != '1',
                        reason='explicit host GPU opt-in required')


@gpu
@pytest.mark.parametrize('rows', [1, 4, 8, 16, 24, 32, 64])
@pytest.mark.parametrize('width', [2048, 3072])
@pytest.mark.parametrize('scale', [0., 1.e-5, 1., 1000.])
@pytest.mark.parametrize('residual_first', [False, True])
def test_preserves_both_BF16_boundaries_at_real_model_width(rows, width, scale, residual_first):
    from sglang.srt.batch_invariant_ops.batch_invariant_ops import mean_dim
    gen = torch.Generator(device='cuda').manual_seed(17)
    x = torch.randn(rows * 2, width, dtype=torch.bfloat16, device='cuda', generator=gen)[::2] * scale
    residual = torch.randn(rows * 3, width, dtype=x.dtype, device='cuda', generator=gen)[::3]
    weight = torch.randn(width, dtype=x.dtype, device='cuda', generator=gen)
    xf = x.float()
    norm = weight * (xf * torch.rsqrt(mean_dim(xf.square(), -1, True) + 1e-5)).to(x.dtype)
    expected = residual + norm if residual_first else norm + residual
    actual = olmo_post_rms_residual(x, residual, weight, 1e-5, residual_first=residual_first)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@gpu
@pytest.mark.parametrize('width', [1, 31, 1024, 1025, 3072, 8193])
def test_chunk_boundaries_nonfinite_and_graph(width):
    from sglang.srt.batch_invariant_ops.batch_invariant_ops import mean_dim
    x = torch.randn(5, width * 2, dtype=torch.bfloat16, device='cuda')[:, :width]
    x[0, 0], x[1, 0], x[2, 0] = float('nan'), float('inf'), -float('inf')
    residual = torch.randn(5, width, dtype=x.dtype, device='cuda')
    weight = torch.ones(width, dtype=x.dtype, device='cuda')
    xf = x.float()
    expected = weight * (xf * torch.rsqrt(mean_dim(xf.square(), -1, True) + 1e-5)).to(x.dtype) + residual
    olmo_post_rms_residual(x, residual, weight, 1e-5)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = olmo_post_rms_residual(x, residual, weight, 1e-5)
    graph.replay()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@gpu
def test_wrapper_matches_actual_native_module_and_keeps_parameter():
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.batch_invariant_ops.batch_invariant_ops import set_batch_invariant_mode
    norm = RMSNorm(2048, eps=1e-5, cast_x_before_out_mul=True).cuda().bfloat16()
    original = norm.weight
    x = torch.randn(16, 2048, dtype=torch.bfloat16, device='cuda')
    residual = torch.randn_like(x)
    with set_batch_invariant_mode():
        expected = norm.forward_native(x) + residual
        actual = post_norm_and_residual(norm, x, residual)
    assert norm.weight is original
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
