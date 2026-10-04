from types import SimpleNamespace as NS

import pytest
import torch

from sglang_recurrent.modeling.ouro_rope import ouro_neox_rope
from sglang_recurrent.modeling.ouro_rope_kv import install_ouro_rope_kv


def test_kv_install_off_and_dependencies(monkeypatch):
    module=NS(forward=lambda *args:None)
    original=module.forward
    monkeypatch.delenv('LOOPSPEC_OURO_FUSED_ROPE_KV',raising=False)
    install_ouro_rope_kv(module)
    assert module.forward is original
    monkeypatch.setenv('LOOPSPEC_OURO_FUSED_ROPE_KV','1')
    monkeypatch.delenv('LOOPSPEC_OURO_FUSED_ROPE',raising=False)
    with pytest.raises(ValueError,match='requires'): install_ouro_rope_kv(module)
    monkeypatch.setenv('LOOPSPEC_OURO_FUSED_ROPE','1')
    monkeypatch.setenv('LOOPSPEC_FORCE_NATIVE_ROPE','1')
    install_ouro_rope_kv(module)
    assert module.forward is not original


def test_kv_keeps_original_without_forward_context(monkeypatch):
    monkeypatch.setenv('LOOPSPEC_OURO_FUSED_ROPE_KV','1')
    monkeypatch.setenv('LOOPSPEC_OURO_FUSED_ROPE','1')
    monkeypatch.setenv('LOOPSPEC_FORCE_NATIVE_ROPE','1')
    module=NS(forward=lambda *args:'original')
    install_ouro_rope_kv(module)
    assert module.forward(None,None,None)=='original'


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
@pytest.mark.parametrize('rows',[1,3,6,19,32])
@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16])
def test_rope_and_fused_cache_write_exact_no_other_slots(rows,dtype):
    from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb
    torch.manual_seed(123)
    dim,qh,kh,size=128,16,4,103
    packed=torch.randn(rows,dim*(qh+2*kh),device='cuda',dtype=dtype)
    q,k,v=packed.split((dim*qh,dim*kh,dim*kh),-1)
    original=packed.clone()
    pos=torch.arange(rows,device='cuda')*3+7
    trig=torch.randn(4096,dim,device='cuda',dtype=torch.float32)
    loc=torch.randperm(size,device='cuda')[:rows].contiguous()
    ck=torch.randn(size,kh,dim,device='cuda',dtype=dtype)
    cv=torch.randn_like(ck)
    expected_ck,expected_cv=ck.clone(),cv.clone()
    cos,sin=trig[pos].chunk(2,-1)
    eq=apply_rotary_emb(q.view(rows,qh,dim),cos,sin,True).reshape(q.shape)
    ek=apply_rotary_emb(k.view(rows,kh,dim),cos,sin,True).reshape(k.shape)
    expected_ck[loc]=ek.view(rows,kh,dim)
    expected_cv[loc]=v.view(rows,kh,dim)
    aq,ak=ouro_neox_rope(pos,q,k,trig,dim,kv=(v,loc,ck,cv))
    for a,b in [(aq,eq),(ak,ek),(ck,expected_ck),(cv,expected_cv),(packed,original)]:
        assert torch.equal(a.contiguous().view(torch.int16),b.contiguous().view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_rope_kv_graph_uses_new_locations_and_tokens():
    dim,rows=64,7
    packed=torch.randn(rows,dim*3,device='cuda',dtype=torch.bfloat16)
    q,k,v=packed.chunk(3,-1)
    pos=torch.arange(rows,device='cuda',dtype=torch.int32)
    trig=torch.randn(512,dim,device='cuda')
    loc=torch.arange(rows,device='cuda',dtype=torch.int32)
    ck=torch.zeros(40,1,dim,device='cuda',dtype=packed.dtype)
    cv=torch.zeros_like(ck)
    ouro_neox_rope(pos,q,k,trig,dim,kv=(v,loc,ck,cv))
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph): actual=ouro_neox_rope(pos,q,k,trig,dim,kv=(v,loc,ck,cv))
    ck.zero_();cv.zero_();pos.add_(20);loc.add_(11);packed.mul_(2)
    graph.replay()
    expected=ouro_neox_rope(pos,q,k,trig,dim)
    assert torch.equal(ck[loc].reshape(k.shape),expected[1])
    assert torch.equal(cv[loc].reshape(v.shape),v)
    assert not ck[:11].count_nonzero() and not ck[18:].count_nonzero()
    assert torch.equal(actual[0],expected[0])
