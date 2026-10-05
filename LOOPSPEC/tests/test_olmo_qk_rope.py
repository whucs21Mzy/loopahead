"""OLMo full-vector norm/rotation fusion keeps released cast/reduction order."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang_recurrent.modeling.olmo_qk_rope import (
    install_olmo_qk_norm_rope, olmo_qk_norm_rope, supports_olmo_qk_norm_rope,
)
from sglang_recurrent.modeling.raven_ops import OlmoRotaryEmbedding


def assert_equal_bits(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    integer_dtype = torch.int32 if actual.dtype == torch.float32 else torch.int16
    assert torch.equal(actual.view(integer_dtype), expected.view(integer_dtype))


def test_cpu_is_rejected_by_kernel_and_original_attention_is_retained(monkeypatch):
    monkeypatch.setenv('LOOPSPEC_OLMO_QK_ROPE', '1')
    monkeypatch.setenv('LOOPSPEC_RAVEN_FUSED_RMS', '1')
    monkeypatch.setenv('LOOPSPEC_RAVEN_FUSED_ROPE', '1')
    q, k, weight = torch.zeros(3, 8), torch.zeros(3, 8), torch.ones(8)
    rope = OlmoRotaryEmbedding(4, 8, 500000.)
    pos = torch.arange(3)
    assert not supports_olmo_qk_norm_rope(pos, q, k, weight, weight, rope.cos_sin_cache, 4)
    with pytest.raises(ValueError, match='CUDA'):
        olmo_qk_norm_rope(pos, q, k, weight, weight, rope.cos_sin_cache, 4, 1e-5, 1e-5)
    calls = []
    original = lambda *args: calls.append(args) or q
    attention = SimpleNamespace(tp_size=1, rotary_emb=rope, forward=original,
                                q_norm=None, k_norm=None)
    install_olmo_qk_norm_rope(attention)
    assert attention.forward(pos, q, None) is q
    assert calls == [(pos, q, None)]


@pytest.mark.parametrize('flag,tp,fused_rms,fused_rope',
    [('0', 1, '1', True), ('1', 2, '1', True),
     ('1', 1, '0', True), ('1', 1, '1', False)])
def test_unsupported_dispatch_keeps_original(flag, tp, fused_rms, fused_rope, monkeypatch):
    monkeypatch.setenv('LOOPSPEC_OLMO_QK_ROPE', flag)
    monkeypatch.setenv('LOOPSPEC_RAVEN_FUSED_RMS', fused_rms)
    original = lambda *args: args
    attention = SimpleNamespace(tp_size=tp, rotary_emb=SimpleNamespace(fused=fused_rope), forward=original)
    assert install_olmo_qk_norm_rope(attention) is attention
    assert attention.forward is original


def test_invalid_dispatch_flag_fails_closed(monkeypatch):
    monkeypatch.setenv('LOOPSPEC_OLMO_QK_ROPE', 'maybe')
    with pytest.raises(ValueError, match='0/1'):
        install_olmo_qk_norm_rope(None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires assigned CUDA GPU')
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize('rows', [0, 1, 3, 8, 16, 24])
def test_equal_width_qk_matches_native_norm_and_rotation_bitwise(rows, dtype, monkeypatch):
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.batch_invariant_ops.batch_invariant_ops import set_batch_invariant_mode
    from sglang_recurrent.modeling.raven_norm import install_raven_rmsnorm
    monkeypatch.setenv('LOOPSPEC_RAVEN_FUSED_ROPE', '1')
    monkeypatch.setenv('LOOPSPEC_RAVEN_FUSED_RMS', '1')
    generator = torch.Generator(device='cuda').manual_seed(77)
    packed = torch.randn(rows, 3*2048, dtype=dtype, device='cuda', generator=generator)
    if rows:
        # Check signed zeros too; an atol=0 numerical comparison alone cannot
        # prove their bit identity across fused arithmetic/casts.
        packed[:, 0] = -0.
        packed[:, 64] = 0.
        packed[:, 2048] = 0.
        packed[:, 2048+64] = -0.
    q, k, _ = packed.split(2048, -1)
    norms = [RMSNorm(2048, eps=eps, cast_x_before_out_mul=True).cuda().to(dtype=dtype)
             for eps in (1e-5, 2e-5)]
    with torch.no_grad():
        for norm in norms:
            norm.weight.copy_(torch.randn(2048, dtype=dtype, device='cuda', generator=generator)*.3+.7)
    rope = OlmoRotaryEmbedding(128, 4096, 500000.).cuda().to(dtype=dtype)
    pos = torch.arange(rows, device='cuda') + 3072
    with set_batch_invariant_mode():
        expected = rope(pos, norms[0].forward_native(q), norms[1].forward_native(k))
        actual = olmo_qk_norm_rope(pos, q, k, *(norm.weight for norm in norms),
            rope.cos_sin_cache, 128, *(norm.variance_epsilon for norm in norms))
        for a, b in zip(actual, expected):
            assert a.is_contiguous() and a.stride() == b.stride()
            assert_equal_bits(a, b)
        if rows:
            for norm in norms:
                install_raven_rmsnorm(norm)
            split = rope(pos, norms[0](q), norms[1](k))
            for a, b in zip(actual, split):
                assert_equal_bits(a, b)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = olmo_qk_norm_rope(pos, q, k, *(norm.weight for norm in norms),
                    rope.cos_sin_cache, 128, *(norm.variance_epsilon for norm in norms))
            packed.add_(.125)
            pos.add_(3)
            graph.replay()
            expected = rope(pos, norms[0].forward_native(q), norms[1].forward_native(k))
            for a, b in zip(captured, expected):
                assert_equal_bits(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires assigned CUDA GPU')
def test_installed_attention_consumes_fused_result_without_extra_projection(monkeypatch):
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.models.olmo2 import Olmo2Attention
    from sglang.srt.batch_invariant_ops.batch_invariant_ops import set_batch_invariant_mode
    monkeypatch.setenv('LOOPSPEC_OLMO_QK_ROPE', '1')
    monkeypatch.setenv('LOOPSPEC_RAVEN_FUSED_RMS', '1')
    monkeypatch.setenv('LOOPSPEC_RAVEN_FUSED_ROPE', '1')
    attention = Olmo2Attention.__new__(Olmo2Attention)
    nn.Module.__init__(attention)
    attention.tp_size, attention.alt_stream = 1, None
    attention.q_size = attention.kv_size = 2048
    attention.q_norm = RMSNorm(2048, eps=1e-5, cast_x_before_out_mul=True).cuda().bfloat16()
    attention.k_norm = RMSNorm(2048, eps=1e-5, cast_x_before_out_mul=True).cuda().bfloat16()
    attention.rotary_emb = OlmoRotaryEmbedding(128, 128, 500000.).cuda()
    calls, consumed = [], []
    attention.qkv_proj = lambda x: (calls.append('qkv') or x, None)
    attention.attn = lambda q, k, v, batch: consumed.append((q, k, v)) or q
    attention.o_proj = lambda x: (calls.append('o') or x, None)
    original = attention.forward
    x = torch.randn(8, 3*2048, device='cuda', dtype=torch.bfloat16)
    pos = torch.arange(8, device='cuda')
    with set_batch_invariant_mode():
        expected = original(pos, x, None)
        calls.clear()
        install_olmo_qk_norm_rope(attention)
        actual = attention(pos, x, None)
        assert calls == ['qkv', 'o']
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(consumed[0][1], consumed[1][1], rtol=0, atol=0)
        assert consumed[1][2].data_ptr() == x[:, 2*2048:].data_ptr()
        # GQA is an unchanged original norm/rotation fallback, not a hidden
        # second QKV projection or silently headwise normalization.
        attention.kv_size = 512
        attention.k_norm = RMSNorm(512, eps=1e-5, cast_x_before_out_mul=True).cuda().bfloat16()
        x = torch.randn(3, 2048+2*512, device='cuda', dtype=torch.bfloat16)
        calls.clear()
        actual = attention(pos[:3], x, None)
        assert calls == ['qkv', 'o']
        torch.testing.assert_close(actual, original(pos[:3], x, None), rtol=0, atol=0)
