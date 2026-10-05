"""Assigned-GPU checks for OLMo's FP32 half-pair rotary arithmetic."""
import pytest
import torch

from sglang_recurrent.modeling.raven_ops import OlmoRotaryEmbedding


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires assigned CUDA GPU')


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('kv_heads', [16, 4])
@pytest.mark.parametrize('fused', [False, True])
def test_olmo_rope_target_device_context_and_hf_products(dtype, kv_heads, fused, monkeypatch):
    monkeypatch.setenv('LOOPSPEC_RAVEN_FUSED_ROPE', '1' if fused else '0')
    # SGLang construction happens in a device context, without a subsequent
    # blanket model.to(). A CPU-only frequency buffer must not survive it.
    with torch.device('cuda'):
        rope = OlmoRotaryEmbedding(128, 128, 500000).to(dtype=dtype)
    assert rope.inv_freq.is_cuda and rope.cos_sin_cache.is_cuda
    assert rope.inv_freq.dtype == rope.cos_sin_cache.dtype == torch.float32
    generator = torch.Generator(device='cuda').manual_seed(53)
    packed = torch.randn(3, (16+2*kv_heads)*128, dtype=dtype, device='cuda', generator=generator)
    q, k, _ = packed.split([16*128, kv_heads*128, kv_heads*128], -1)
    pos = torch.tensor([0, 29, 127], device='cuda')
    cos, sin = rope.cos_sin_cache[pos].chunk(2, -1)
    cos = torch.cat((cos, cos), -1).unsqueeze(1)
    sin = torch.cat((sin, sin), -1).unsqueeze(1)
    for actual, value in zip(rope(pos, q, k), (q, k)):
        heads = value.reshape(3, -1, 128)
        first, second = heads.chunk(2, -1)
        expected = (heads*cos + torch.cat((-second, first), -1)*sin).to(dtype).reshape_as(value)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    before = rope.cos_sin_cache.clone()
    rope.to(dtype=torch.float16)
    torch.testing.assert_close(before, rope.cos_sin_cache, rtol=0, atol=0)


@pytest.mark.parametrize('rows', [0, 1, 3, 8, 16, 24])
def test_olmo_fused_rope_preserves_storage_and_exact_torch_products(rows, monkeypatch):
    monkeypatch.setenv('LOOPSPEC_RAVEN_FUSED_ROPE', '1')
    rope = OlmoRotaryEmbedding(128, 4096, 500000).cuda()
    storage = torch.randn(rows, 3*2048, dtype=torch.bfloat16, device='cuda')
    q, k, _ = storage.split(2048, -1)
    positions = torch.arange(rows, device='cuda') + 2048
    actual = rope(positions, q, k)
    rope.fused = False
    expected = rope(positions, q, k)
    for a, b in zip(actual, expected):
        assert a.is_contiguous() and a.stride() == b.stride()
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_olmo_fused_rope_captured_graph_replay(monkeypatch):
    monkeypatch.setenv('LOOPSPEC_RAVEN_FUSED_ROPE', '1')
    rope = OlmoRotaryEmbedding(128, 128, 500000).cuda()
    q = torch.randn(8, 2048, dtype=torch.bfloat16, device='cuda')
    k = torch.randn_like(q)
    positions = torch.arange(8, device='cuda') + 32
    rope(positions, q, k)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = rope(positions, q, k)
    positions.add_(7)
    graph.replay()
    rope.fused = False
    for a, b in zip(actual, rope(positions, q, k)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize('width', [2048, 512])
def test_olmo_full_vector_qk_norm_fusion_strided_and_bitwise_native(width, monkeypatch):
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.batch_invariant_ops.batch_invariant_ops import set_batch_invariant_mode
    from sglang_recurrent.modeling.raven_norm import install_raven_rmsnorm
    monkeypatch.setenv('LOOPSPEC_RAVEN_FUSED_RMS', '1')
    norm = RMSNorm(width, eps=1e-5, cast_x_before_out_mul=True).cuda().bfloat16()
    with torch.no_grad():
        norm.weight.copy_(torch.randn_like(norm.weight) * .2 + 1.)
    x = torch.randn(8, width*3, dtype=torch.bfloat16, device='cuda')[:, width:2*width]
    weight = norm.weight
    with set_batch_invariant_mode():
        expected = norm.forward_native(x)
        install_raven_rmsnorm(norm)
        actual = norm(x)
    assert norm.weight is weight
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize('rows', [1, 4, 16, 24])
def test_olmo_attention_dispatch_qk_is_bitwise_native_and_graph_safe(rows, monkeypatch):
    from test_raven_olmo_support import _tiny_block
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.batch_invariant_ops.batch_invariant_ops import set_batch_invariant_mode
    from sglang_recurrent.modeling.raven_norm import install_raven_rmsnorm
    monkeypatch.setenv('LOOPSPEC_RAVEN_FUSED_RMS', '1')
    monkeypatch.setenv('LOOPSPEC_OLMO_QK_NORM_DISPATCH', '1')
    block = _tiny_block(monkeypatch).cuda()
    attn = block.self_attn
    for name in ('q_norm', 'k_norm'):
        norm = RMSNorm(2048, eps=1e-5, cast_x_before_out_mul=True).cuda().bfloat16()
        with torch.no_grad():
            norm.weight.copy_(torch.randn_like(norm.weight) * .2 + 1.)
        setattr(attn, name, install_raven_rmsnorm(norm))
    x = torch.randn(rows, 3*2048, dtype=torch.bfloat16, device='cuda')
    q, k, _ = x.split(2048, -1)
    with set_batch_invariant_mode():
        expected = (attn.q_norm.forward_native(q), attn.k_norm.forward_native(k))
        for actual, target in zip(attn._apply_qk_norm(q, k), expected):
            torch.testing.assert_close(actual, target, rtol=0, atol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = attn._apply_qk_norm(q, k)
        x.add_(.125)
        graph.replay()
        expected = (attn.q_norm.forward_native(q), attn.k_norm.forward_native(k))
        for value, target in zip(actual, expected):
            torch.testing.assert_close(value, target, rtol=0, atol=0)
