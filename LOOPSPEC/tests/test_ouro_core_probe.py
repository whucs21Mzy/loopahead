"""Fixed-state protocol and restoration safety, without GPU access."""
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from sglang_recurrent.loopspec.metadata import MetadataRow, payload_size, payload_views
from sglang_recurrent.loopspec.ouro_core_probe import FixedState, timing_summary, width_plan, tensor_digest


@pytest.mark.parametrize('width', [4,8,12,16])
def test_padding_does_not_change_fixed_real_nodes_or_add_sibling_edges(width):
    plan = width_plan((10,11,12,13), (0,1,1,2),
        ((True,False,False,False), (True,True,False,False),
         (True,False,True,False), (True,True,False,True)), width)
    assert plan['tokens'][:4] == [10,11,12,13]
    assert plan['depths'][:4] == [0,1,1,2]
    assert [row[:count] for row,count in zip(plan['ancestors'],
        [plan['sums'][i+1]-plan['sums'][i] for i in range(width)])] == [
            [0],[0,1],[0,2],[0,1,3],*([i] for i in range(4,width))]


def test_nonclosed_prefix_is_rejected():
    with pytest.raises(ValueError,match='topologically closed'):
        width_plan((10,11,12,13,14), (0,1,1,2,1),
            ((True,False,False,False,True),)*5, 4)


def test_timing_summary_requires_real_nonnegative_samples():
    assert timing_summary([1,3,2])['median'] == 2
    for values in ([],[-1],[float('nan')],[float('inf')]):
        with pytest.raises(ValueError): timing_summary(values)


def test_tensor_digest_supports_scalar_ring_and_bfloat16_hidden():
    inputs=[torch.tensor(3),torch.ones(4,3,dtype=torch.bfloat16)]
    assert tensor_digest(inputs)==tensor_digest([x.clone() for x in inputs])
    assert tensor_digest(inputs)!=tensor_digest([torch.tensor(4),inputs[1]])


def state_fixture():
    n,t,h = 2,4,3
    payload = torch.zeros(payload_size(n+t),dtype=torch.uint8)
    values,_ = payload_views(payload,n+t)
    values[MetadataRow.REQUEST,:n] = torch.tensor([1,3])
    source = NS(normal=n,tree=t,payload=payload,tree_hidden=torch.ones(t,h),
        hidden=torch.ones(n+t,h),cache=torch.arange(n+t),
        ancestors=torch.eye(t,dtype=torch.int32),sums=torch.arange(t+1,dtype=torch.int32),
        prefix=torch.tensor([7],dtype=torch.int32))
    k=torch.arange(40.).reshape(20,2)
    v=k.clone()+100
    mapping=torch.arange(50).reshape(5,10)
    graph=NS(recurrent_hidden_bank=torch.arange(18.).reshape(6,h),
        recurrent_token_bank=torch.arange(6),recurrent_position_bank=torch.arange(6)+10,
        decode_slots=NS(allocation_cursor=torch.tensor(3),next=9,ring_head=9,live={1,2,3}),
        model_runner=NS(req_to_token_pool=NS(req_to_token=mapping),
            model=NS(attention_layers={'recurrent':[NS(layer_id=0)]}),
            token_to_kv_pool=NS(get_key_buffer=lambda _:k,get_value_buffer=lambda _:v)))
    return NS(graph=graph),source,k,v


def test_every_written_live_input_including_tree_topology_is_restored():
    joint,source,k,v=state_fixture()
    saved=FixedState(joint,source,[0,2],[4,5,6,7,8,9])
    joint.graph.recurrent_hidden_bank[[0,2]]=0
    joint.graph.recurrent_token_bank[[0,2]]=0
    joint.graph.recurrent_position_bank[[0,2]]=0
    joint.graph.model_runner.req_to_token_pool.req_to_token[[1,3]]=0
    joint.graph.decode_slots.allocation_cursor.fill_(99)
    k[4:10]=0
    v[4:10]=0
    for field in ('payload','cache','hidden','tree_hidden','ancestors','sums','prefix'):
        getattr(source,field).zero_()
    saved.restore()
    for actual,expected in ((source.payload,saved.payload),(source.hidden,saved.hidden),
        (source.tree_hidden,saved.tree),(source.cache,saved.cache),
        (source.ancestors,saved.ancestors),(source.sums,saved.sums),(source.prefix,saved.prefix)):
        assert torch.equal(actual,expected)
    assert torch.equal(k.index_select(0,saved.kv_ids),saved.kv[0][1])
    assert torch.equal(v.index_select(0,saved.kv_ids),saved.kv[1][1])
    assert torch.equal(joint.graph.recurrent_hidden_bank.index_select(0,saved.state_ids),saved.bank)


def test_aliasing_or_cpu_allocator_mutation_fails_closed():
    joint,source,_,_=state_fixture()
    with pytest.raises(ValueError,match='alias'):
        FixedState(joint,source,[0,2],[4,4])
    saved=FixedState(joint,source,[0,2],[4,5])
    joint.graph.decode_slots.next+=1
    with pytest.raises(AssertionError,match='CPU KV ownership'): saved.restore()


def test_probe_arm_is_explicit_and_output_export_preserves_text(tmp_path):
    sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
    bench=importlib.import_module('benchmark_ouro_core_latency')
    choices=bench.arms(tmp_path)
    assert [x['name'] for x in choices]==['loopspec','joint_joined','joint_fixed_probe']
    assert 'LOOPSPEC_OURO_CORE_PROBE_DIR' not in choices[1]['env']
    assert choices[2]['env']['LOOPSPEC_OURO_CORE_PROBE_DIR']==str(tmp_path/'fixed_core_probe')
    for name in ('joint_joined','joint_fixed_probe'):
        folder=tmp_path/'gpu8_ouro/screen'/name/'online16'
        folder.mkdir(parents=True)
        (folder/'requests.json').write_text(json.dumps([dict(round=0,prompt_id=1,
            output_ids=[7,2],prompt_token_ids=[3],text='Final answer: 49, 0',
            finish_reason={'type':'stop'})]))
    bench.export_outputs(tmp_path)
    assert 'Final answer: 49, 0' in (tmp_path/'model_outputs.txt').read_text()
    assert json.loads((tmp_path/'probe_output_parity.json').read_text())['diagnostic_vs_joined_output_ids_exact']
