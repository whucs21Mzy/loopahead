from types import SimpleNamespace as NS

import pytest
import torch

from sglang_recurrent.modeling.ouro_rope import install_ouro_rope, ouro_neox_rope


def native(positions, q, k, cache, dim):
    from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb
    cos, sin = cache.index_select(0, positions.flatten()).chunk(2, -1)
    return tuple(apply_rotary_emb(x.view(x.shape[0], -1, dim), cos, sin, True)
                 .reshape(x.shape) for x in (q, k))


def test_default_off_and_explicit_cpu_fallback(monkeypatch):
    fn = lambda *args: ('q', 'k')
    mod = NS(_forward_method=fn, cos_sin_cache=torch.zeros(8, 4),
             is_neox_style=True, rotary_dim=4, head_size=4)
    monkeypatch.delenv('LOOPSPEC_OURO_FUSED_ROPE', raising=False)
    install_ouro_rope(mod)
    assert mod._forward_method is fn
    monkeypatch.setenv('LOOPSPEC_OURO_FUSED_ROPE', '1')
    monkeypatch.setenv('LOOPSPEC_FORCE_NATIVE_ROPE', '1')
    install_ouro_rope(mod)
    assert mod._forward_method is not fn
    assert mod._forward_method(torch.tensor([0]), torch.ones(1,4), torch.ones(1,4)) == ('q', 'k')


def test_bad_flags_and_missing_native_guard(monkeypatch):
    monkeypatch.setenv('LOOPSPEC_OURO_FUSED_ROPE', 'yes')
    with pytest.raises(ValueError, match='0/1'): install_ouro_rope(None)
    monkeypatch.setenv('LOOPSPEC_OURO_FUSED_ROPE', '1')
    monkeypatch.delenv('LOOPSPEC_FORCE_NATIVE_ROPE', raising=False)
    with pytest.raises(ValueError, match='FORCE_NATIVE'): install_ouro_rope(None)


def test_cpu_kernel_rejected():
    with pytest.raises(ValueError, match='CUDA'):
        ouro_neox_rope(torch.tensor([0]), torch.ones(1,4), torch.ones(1,4), torch.zeros(8,4), 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('rows', [1,3,6,16,19,32,97])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
@pytest.mark.parametrize('heads', [(16,16), (16,4)])
def test_products_round_before_sum_exactly(rows, dtype, heads):
    torch.manual_seed(42)
    dim, (qh, kh) = 128, heads
    packed = torch.randn(rows, (qh + 2*kh)*dim, device='cuda', dtype=dtype)
    q, k, _ = packed.split((qh*dim, kh*dim, kh*dim), -1)
    original = packed.clone()
    # Use the same trig values as the serving module rather than introducing
    # a separate frequency calculation into the numerical comparison.
    angle = torch.arange(4096, device='cuda', dtype=torch.float32)[:,None] * torch.arange(64, device='cuda')[None,:] / 4096
    cache = torch.cat((angle.cos(),angle.sin()), -1)
    positions = (torch.arange(rows, device='cuda')*41+9) % 4096
    expected = native(positions, q, k, cache, dim)
    actual = ouro_neox_rope(positions,q,k,cache,dim)
    for a,b in zip(actual,expected):
        assert a.is_contiguous() and torch.equal(a.view(torch.int16),b.view(torch.int16))
    assert torch.equal(packed,original)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_graph_reuse_cache_dtype_and_noncontiguous_rows():
    dim=64
    packed=torch.randn(12,3*dim,device='cuda',dtype=torch.bfloat16)[::2]
    q,k,_=packed.chunk(3,-1)
    cache=torch.randn(128,dim,device='cuda',dtype=torch.bfloat16)
    pos=torch.arange(q.shape[0],device='cuda',dtype=torch.int32)
    ouro_neox_rope(pos,q,k,cache,dim)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph): actual=ouro_neox_rope(pos,q,k,cache,dim)
    pos.add_(7)
    packed.add_(.25)
    graph.replay()
    for a,b in zip(actual,native(pos,q,k,cache,dim)):
        assert torch.equal(a.view(torch.int16),b.view(torch.int16))
