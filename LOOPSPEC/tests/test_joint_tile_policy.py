from contextlib import nullcontext
from dataclasses import dataclass
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from sglang_recurrent.loopspec.joint_core import RavenJointCoreGraphs, parse_m16_widths
from sglang_recurrent.loopspec.joint_core_k import RavenJointCoreKGraphs
from sglang_recurrent.modeling.contracts import RecurrentState
from sglang_recurrent.modeling.invariant_gemm import projection_tile

WIDTHS = '22,23,24,25,26,28,30'


def test_explicit_widths_do_not_extrapolate_to_unmeasured_shapes():
    assert parse_m16_widths('')==parse_m16_widths('  ')==frozenset()
    assert parse_m16_widths(WIDTHS)=={22,23,24,25,26,28,30}
    assert not parse_m16_widths(WIDTHS)&{17,18,19,20,21,27,29,31,32}


@pytest.mark.parametrize('bad', ['22,22','0','65','22,','adaptive32','-1','22.0'])
def test_invalid_width_profiles_fail_closed(bad):
    with pytest.raises(ValueError): parse_m16_widths(bad)


@pytest.mark.parametrize('n,t,expected', [(14,8,16),(9,8,32),(11,8,32),(22,8,16),(23,8,32)])
@pytest.mark.parametrize('K', [1,4,8,16])
def test_real_joined_width_controls_every_K_step_without_padding_or_changing_native_policy(monkeypatch,n,t,expected,K):
    from sglang_recurrent.loopspec import joint_core as module
    monkeypatch.setattr(module,'forward_context',lambda _:nullcontext())
    @dataclass
    class Metadata:
        kv_indptr: object
        attn_logits: object
        attn_lse: object
        num_kv_splits: object
    width=n+t
    batch=NS(**{name:torch.arange(width) for name in
        ('input_ids','positions','req_pool_indices','seq_lens','orig_seq_lens','out_cache_loc')})
    shape=NS(normal=n,tree=t,hidden=torch.zeros(width,4),injected=torch.ones(width,4),
        batch=batch,attn=NS(forward_metadata=Metadata(torch.arange(width+1),torch.zeros(width,1),
            torch.zeros(width,1),torch.ones(width))),group_attn=None)
    calls=[]
    def forward(state,part):
        calls.append((part.batch_size,state.hidden.shape[0],projection_tile(part.batch_size,'adaptive32')))
        return RecurrentState(state.hidden+1,state.positions,state.injected)
    joint=RavenJointCoreGraphs.__new__(RavenJointCoreGraphs)
    joint.graph=NS(model_runner=NS(model=NS(recurrent_executor=forward)))
    joint.m16_widths=parse_m16_widths(WIDTHS)
    joint._run=lambda step,mode,**_:joint._forward_model(step,mode)
    cycle=NS(steps=(shape,)*K)
    RavenJointCoreKGraphs._run(NS(joint=joint,stride=K),cycle)
    assert calls==[(width,width,expected)]*K
    assert torch.equal(shape.hidden,torch.ones(width,4)*K)
    assert projection_tile(width,'adaptive32')==(32 if 16<width<=32 else 16)
    calls.clear()
    joint._forward_model(shape,'split')
    assert calls==[(n,n,32 if 16<n<=32 else 16),(t,t,32 if 16<t<=32 else 16)]


def test_cpu_ledger_counts_graphs_real_K_steps_and_rows_without_carry_between_requests():
    joint=RavenJointCoreGraphs.__new__(RavenJointCoreGraphs)
    joint.mode='joined'
    joint.tile_ledger=True
    joint.m16_widths=parse_m16_widths(WIDTHS)
    joint.native_tile_policy='adaptive32'
    request=NS()
    joint.record_tile_work(request,14,8,4)
    joint.record_tile_work(request,14,8,4)
    joint.record_tile_work(request,9,8,1)
    assert request.joint_core_tile_width_counts=={'14+8:M16':[2,8,176],'9+8:M32':[1,1,17]}
    new=NS()
    joint.record_tile_work(new,14,8,4)
    assert new.joint_core_tile_width_counts=={'14+8:M16':[1,4,88]}
    joint.tile_ledger=False
    untouched=NS()
    joint.record_tile_work(untouched,14,8,4)
    assert vars(untouched)=={}


def bench():
    sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
    return importlib.import_module('benchmark_raven_joint_tiles')


def test_throughput_ablation_changes_only_joined_tile_profile_and_no_diagnostics():
    choices=bench().arms(bench().REPO/'models/Recurrent-OLMo-2-0425-train-recurrence-32')
    old,new=choices[1:]
    assert choices[0]['arm']=='loopspec'
    assert all(row['K']==4 and row['second']==16 for row in choices)
    assert old['nodes']==new['nodes']==8 and old['depth']==new['depth']==6
    assert {key:value for key,value in old.items() if key not in ('env','name')}=={
            key:value for key,value in new.items() if key not in ('env','name')}
    changes={key for key in old['env'] if old['env'][key]!=new['env'][key]}
    assert changes=={bench().FLAG}
    assert all(row['env']['LOOPSPEC_RAVEN_SMALL_GEMM_TILE']=='adaptive32' for row in choices)
    assert all('LOOPSPEC_RAVEN_JOINT_COST_DIR' not in row['env'] for row in choices)
    assert old['env']['LOOPSPEC_RAVEN_JOINT_Q1_TILE_LEDGER']==new['env']['LOOPSPEC_RAVEN_JOINT_Q1_TILE_LEDGER']=='1'


def test_ledger_requires_complete_actual_joint_work_and_captured_policy():
    import json
    spec=dict(arm='fusion',env={bench().FLAG:WIDTHS})
    metrics=dict(joint_core_tile_m16_widths=json.dumps(sorted(parse_m16_widths(WIDTHS))),
        joint_core_tile_width_counts=json.dumps({'14+8:M16':[2,8,176],'9+8:M32':[1,4,68]}),
        joint_core_graph_launches=3,joint_core_batches=12)
    records=[dict(prompt_id=0,metrics=metrics)]
    result=bench().tile_work(spec,records,[0])
    assert result['joint_calls']==3 and result['m16_override_calls']==2
    assert result['m16_override_call_fraction']==2/3
    metrics['joint_core_batches']=13
    with pytest.raises(ValueError,match='cover'): bench().tile_work(spec,records,[0])
    metrics['joint_core_batches']=12
    metrics['joint_core_tile_m16_widths']='[]'
    with pytest.raises(ValueError,match='match'): bench().tile_work(spec,records,[0])


def test_pooled_gain_is_not_promoted_when_only_one_order_wins_or_core_work_changes():
    def report(name,speed):
        return dict(name=name,validated_output=dict(eligible=True,tok_s=speed,cycles=100,
            actual_core_batches=400,actual_core_row_iterations=800))
    names=['loopspec_K4','fusion_tile_native','fusion_tile_widths']
    pooled=[report(names[0],90),report(names[1],100),report(names[2],102)]
    rounds=[[report(names[0],90),report(names[1],100),report(names[2],105)],
            [report(names[0],90),report(names[2],99),report(names[1],100)]]
    result=bench().compare(pooled,rounds)
    assert not result['stable_3_percent_gain'] and result['pooled_gain_percent']==pytest.approx(2.)
    assert result['cycles_unchanged']
    pooled[-1]['validated_output']['cycles']=101
    assert not bench().compare(pooled,rounds)['cycles_unchanged']
