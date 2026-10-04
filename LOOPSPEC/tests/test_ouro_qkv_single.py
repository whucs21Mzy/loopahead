import importlib
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from sglang_recurrent.modeling import skinny_gemm
from sglang_recurrent.loopspec.ouro_qkv_core_probe import qkv_dispatch


def test_single_pass_allocates_only_final_output_and_launches_once(monkeypatch):
    allocations,calls=[],[]
    original_empty=torch.empty
    def empty(shape,**kwargs):
        allocations.append((shape,kwargs['dtype']))
        return original_empty(shape,**kwargs)
    class Kernel:
        def __getitem__(self,grid):
            def call(*args,**kwargs): calls.append((grid,args[2].dtype))
            return call
    monkeypatch.setattr(skinny_gemm.torch,'empty',empty)
    monkeypatch.setattr(skinny_gemm,'_partial',Kernel())
    monkeypatch.setattr(skinny_gemm,'_reduce',None)
    operand=NS(ndim=2,is_cuda=True,device=torch.device('cpu'),dtype=torch.bfloat16,
        shape=(19,2048),is_contiguous=lambda:True,stride=lambda axis:2048)
    weight=NS(**{**operand.__dict__,'shape':(6144,2048)})
    result=skinny_gemm.skinny_linear(operand,weight,splits=1)
    assert result.shape==(19,6144)
    assert allocations==[((19,6144),torch.bfloat16)]
    assert len(calls)==1 and calls[0][1]==torch.bfloat16


def test_temporary_projection_hooks_are_restored_on_failure():
    original=lambda x:(x,None)
    module=NS(forward=original,tp_size=1,bias=None,
        quant_method=type('UnquantizedLinearMethod',(),{})())
    blocks=[NS(self_attn=NS(qkv_proj=module))]
    with pytest.raises(RuntimeError,match='sample failed'):
        with qkv_dispatch(blocks,'single'):
            assert module.forward is not original
            raise RuntimeError('sample failed')
    assert module.forward is original


def test_cold_probe_arms_hold_draft_strategy_and_silu_default(tmp_path):
    sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
    bench=importlib.import_module('benchmark_ouro_qkv_cold')
    arms=bench.arms(tmp_path)
    assert [x['name'] for x in arms]==['loopspec','joint_joined','joint_qkv_legacy',
        'joint_qkv_single','joint_qkv_core_probe']
    for row in arms:
        assert 'LOOPSPEC_OURO_FUSED_SILU' not in row['env']
    base,legacy,single,probe=arms[1:]
    for field in ('nodes','depth','gate','K','updates','reserve'):
        assert base[field]==legacy[field]==single[field]==probe[field]
    assert legacy['env']['LOOPSPEC_OURO_QKV_SINGLE_PASS']=='0'
    assert single['env']['LOOPSPEC_OURO_QKV_SINGLE_PASS']=='1'


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
@pytest.mark.parametrize('rows',[1,17,19,21,23,32])
@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16])
@pytest.mark.parametrize('shape',[(137,193),(6144,2048)])
def test_one_pass_exactly_matches_old_accumulation(rows,dtype,shape):
    n,k=shape
    x=torch.randn(rows,k,device='cuda',dtype=dtype)
    weight=torch.randn(n,k,device='cuda',dtype=dtype)*.01
    old=skinny_gemm.skinny_linear(x,weight,splits=1,single_pass=False)
    new=skinny_gemm.skinny_linear(x,weight,splits=1,single_pass=True)
    assert torch.equal(old.view(torch.int16),new.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_bias_keeps_correct_legacy_reduce_and_empty_rows():
    x=torch.randn(19,256,device='cuda',dtype=torch.bfloat16)
    weight=torch.randn(128,256,device='cuda',dtype=x.dtype)
    bias=torch.randn(128,device='cuda',dtype=x.dtype)
    old=skinny_gemm.skinny_linear(x,weight,bias,splits=1,single_pass=False)
    new=skinny_gemm.skinny_linear(x,weight,bias,splits=1,single_pass=True)
    assert torch.equal(old,new)
    assert skinny_gemm.skinny_linear(x[:0],weight,splits=1).shape==(0,128)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_single_pass_cuda_graph_reuses_input_and_weight():
    x=torch.randn(19,2048,device='cuda',dtype=torch.bfloat16)
    weight=torch.randn(6144,2048,device='cuda',dtype=x.dtype)*.01
    skinny_gemm.skinny_linear(x,weight,splits=1)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph): out=skinny_gemm.skinny_linear(x,weight,splits=1)
    x.mul_(.5)
    graph.replay()
    expected=skinny_gemm.skinny_linear(x,weight,splits=1,single_pass=False)
    assert torch.equal(out.view(torch.int16),expected.view(torch.int16))
