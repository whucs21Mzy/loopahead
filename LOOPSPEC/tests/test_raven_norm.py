"""Deterministic chunk reduction and Huginn's narrow pre-weight cast survive fusion."""
import pytest
import torch

from sglang_recurrent.modeling.raven_norm import raven_rmsnorm, install_raven_rmsnorm


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('rows', [1, 3, 8, 16, 24, 32, 64])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize('scale', [0., 1.e-5, 1., 1000.])
def test_raven_rms_matches_invariant_native(rows, dtype, scale):
    from sglang.srt.batch_invariant_ops.batch_invariant_ops import mean_dim
    torch.manual_seed(17)
    # A row-strided view tests the actual gathered/sliced batch layout too.
    storage = torch.randn(rows * 2, 5280, dtype=dtype, device='cuda') * scale
    x = storage[::2]
    weight = torch.randn(5280, dtype=dtype, device='cuda')
    xf = x.float()
    expected = weight * (xf * torch.rsqrt(mean_dim(xf.pow(2), -1, True) + 1.e-5)).to(dtype)
    actual = raven_rmsnorm(x, weight, 1.e-5)
    assert torch.equal(actual.view(torch.int16 if dtype != torch.float32 else torch.int32),
                       expected.view(torch.int16 if dtype != torch.float32 else torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('width', [1, 31, 1024, 1025, 5280, 8193])
def test_raven_rms_chunk_boundaries(width):
    from sglang.srt.batch_invariant_ops.batch_invariant_ops import mean_dim
    x = torch.randn(3, width * 2, dtype=torch.bfloat16, device='cuda')[:, :width]
    weight = torch.randn(width, dtype=x.dtype, device=x.device)
    xf = x.float()
    expected = weight * (xf * torch.rsqrt(mean_dim(xf.pow(2), -1, True) + 1.e-6)).to(x.dtype)
    actual = raven_rmsnorm(x, weight, 1.e-6)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_raven_rms_nonfinite_semantics_and_graph():
    from sglang.srt.batch_invariant_ops.batch_invariant_ops import mean_dim
    x = torch.randn(4, 5280, dtype=torch.bfloat16, device='cuda')
    x[0, 0], x[1, 0], x[2, 0] = float('nan'), float('inf'), -float('inf')
    weight = torch.ones(5280, dtype=x.dtype, device=x.device)
    xf = x.float()
    expected = weight * (xf * torch.rsqrt(mean_dim(xf.pow(2), -1, True) + 1.e-5)).to(x.dtype)
    raven_rmsnorm(x, weight, 1.e-5)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = raven_rmsnorm(x, weight, 1.e-5)
    graph.replay()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


def test_raven_rms_rejects_cpu():
    with pytest.raises(ValueError, match='CUDA'):
        raven_rmsnorm(torch.ones(2, 4), torch.ones(4), 1.e-5)


def test_raven_rms_install_disabled_preserves_identity(monkeypatch):
    from types import SimpleNamespace
    fn = lambda *args: None
    norm = SimpleNamespace(_forward_method=fn)
    monkeypatch.delenv('LOOPSPEC_RAVEN_FUSED_RMS', raising=False)
    assert install_raven_rmsnorm(norm) is norm
    assert norm._forward_method is fn


def test_raven_rms_install_cpu_and_nondeterministic_fallback(monkeypatch):
    from types import SimpleNamespace
    from sglang.srt import batch_invariant_ops
    calls = []
    sentinel = object()
    def original(*args):
        calls.append(args)
        return sentinel
    norm = SimpleNamespace(_forward_method=original)
    monkeypatch.setenv('LOOPSPEC_RAVEN_FUSED_RMS', '1')
    monkeypatch.setattr(batch_invariant_ops, 'is_batch_invariant_mode_enabled', lambda: False)
    install_raven_rmsnorm(norm)
    x = torch.ones(2, 4)
    assert norm._forward_method(x) is sentinel
    assert calls == [(x, None, None)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_installed_raven_rms_matches_actual_native(monkeypatch):
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.batch_invariant_ops.batch_invariant_ops import set_batch_invariant_mode
    monkeypatch.setenv('LOOPSPEC_RAVEN_FUSED_RMS', '1')
    norm = RMSNorm(5280, eps=1.e-5, cast_x_before_out_mul=True).cuda().bfloat16()
    original_weight = norm.weight
    x = torch.randn(8, 5280, dtype=torch.bfloat16, device='cuda')
    with set_batch_invariant_mode():
        expected = norm.forward_native(x)
        install_raven_rmsnorm(norm)
        actual = norm(x)
    assert norm.weight is original_weight
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('epsilon', [0., 1.e-8, 1.e-5, 1.])
def test_raven_rms_tiny_values_and_signed_zeros(epsilon):
    from sglang.srt.batch_invariant_ops.batch_invariant_ops import mean_dim
    values = torch.tensor([0., -0., 1.e-40, -1.e-40, 1.e-25, -1.e-25, 1.e-10, -1.e-10],
                          dtype=torch.bfloat16, device='cuda')
    x = values.repeat(2, 660)
    weight = torch.ones(5280, dtype=x.dtype, device=x.device)
    xf = x.float()
    expected = weight * (xf * torch.rsqrt(mean_dim(xf.pow(2), -1, True) + epsilon)).to(x.dtype)
    actual = raven_rmsnorm(x, weight, epsilon)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
