from types import SimpleNamespace as NS

import pytest
import torch

from sglang_recurrent.modeling.ouro_norm import (
    can_fuse_ouro_norm, norm_dispatch, norm_fusion_policy,
    ouro_post_norm_add, ouro_post_norm_add_norm,
)


def test_norm_policy_is_explicit_and_validated(monkeypatch):
    monkeypatch.delenv('LOOPSPEC_OURO_NORM_FUSION', raising=False)
    assert norm_fusion_policy() == 'off'
    for mode in ('post', 'both'):
        monkeypatch.setenv('LOOPSPEC_OURO_NORM_FUSION', mode)
        assert norm_fusion_policy() == mode
    monkeypatch.setenv('LOOPSPEC_OURO_NORM_FUSION', 'auto')
    with pytest.raises(ValueError, match='off/post/both'):
        norm_fusion_policy()


def test_capture_override_restores_on_failure():
    blocks = [NS(ouro_norm_fusion='off'), NS(ouro_norm_fusion='post')]
    with pytest.raises(RuntimeError, match='injected'):
        with norm_dispatch(blocks, 'both'):
            assert all(b.ouro_norm_fusion == 'both' for b in blocks)
            raise RuntimeError('injected')
    assert [b.ouro_norm_fusion for b in blocks] == ['off', 'post']


def test_norm_refuses_cpu_and_serving_falls_back():
    x = torch.ones(2, 2048)
    weight = torch.ones(2048)
    with pytest.raises(ValueError, match='CUDA'):
        ouro_post_norm_add(x, x.clone(), weight, 1e-6)
    with pytest.raises(ValueError, match='CUDA'):
        ouro_post_norm_add_norm(x, x.clone(), weight, 1e-6, weight, 1e-6)
    norm = NS(weight=weight)
    block = NS(ouro_norm_fusion='both', input_layernorm=norm,
        post_attention_layernorm=norm, pre_feedforward_layernorm=norm,
        post_feedforward_layernorm=norm)
    assert not can_fuse_ouro_norm(block, x)
    assert not can_fuse_ouro_norm(NS(ouro_norm_fusion='off'), x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('rows', [1, 4, 8, 13, 24, 64])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
def test_fused_norm_native_outputs_rounding_and_mutation(rows, dtype):
    from sgl_kernel import rmsnorm, fused_add_rmsnorm
    torch.manual_seed(13 + rows)
    x = torch.randn(rows, 2048, device='cuda', dtype=dtype) * 3
    residual = torch.randn_like(x) * .1
    w1 = torch.randn(2048, device='cuda', dtype=dtype) * .1 + 1
    w2 = torch.randn_like(w1) * .1 + 1
    eps = 1e-6
    original_x, original_residual = x.clone(), residual.clone()
    expected = rmsnorm(x, w1, eps)
    actual = ouro_post_norm_add(x, residual, w1, eps)
    assert torch.equal(actual, expected + residual)
    assert torch.equal(x, original_x) and torch.equal(residual, original_residual)
    expected_residual = residual.clone()
    fused_add_rmsnorm(expected, expected_residual, w2, eps)
    actual, returned_residual = ouro_post_norm_add_norm(x, residual, w1, eps, w2, eps)
    assert returned_residual is residual
    assert torch.equal(residual, expected_residual)
    assert torch.equal(actual, expected)
    assert torch.equal(x, original_x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_fused_norm_graph_replay_and_dtype_guard():
    from sgl_kernel import rmsnorm
    x = torch.randn(11, 2048, device='cuda', dtype=torch.bfloat16)
    res = torch.randn_like(x)
    weight = torch.ones(2048, device='cuda', dtype=x.dtype)
    ouro_post_norm_add(x, res, weight, 1e-6)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = ouro_post_norm_add(x, res, weight, 1e-6)
    x.add_(.5)
    graph.replay()
    assert torch.equal(output, rmsnorm(x, weight, 1e-6) + res)
    with pytest.raises(ValueError, match='D2048'):
        ouro_post_norm_add(x.float(), res.float(), weight.float(), 1e-6)
