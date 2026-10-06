import importlib
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from sglang_recurrent.loopspec.ordinary_prewarm import PrewarmEstimate
from sglang_recurrent.loopspec.ordinary_repair import OrdinaryRepairPolicy
from sglang_recurrent.loopspec.repair_head_admission import (
    specific_head_lead,RepairHeadAdmission,RepairMarginalCosts)
from sglang_recurrent.loopspec.repair_marginal_probe import (
    subset_metadata,FixedOrdinaryState,private_ordinary_cycle)
from sglang_recurrent.loopspec.metadata import MetadataRow,payload_size,payload_views
from sglang_recurrent.loopspec.pipeline import continue_pipelined
from test_ordinary_repair import parent,leaf
from test_repair_final_gain import GainExecutor


def estimate(p,rows=(),*,S=32,K=8,committed=2,q2=None,token=7,warm=4,cold=6):
    return specific_head_lead(p,PrewarmEstimate(token,.08,warm,cold),[p,*rows],
        stages=S,step=K,committed=committed,q2_tokens=q2 or {})


def profile(**changes):
    return dict(schema='repair_marginal_core_v1',identity={'model':'test'},costs=[dict(
        kind='ordinary',normal_without=2,tree=0,prefix_upper=4,
        live_state_restored_exact=True,private_full_matches_native=True,rounds=3,samples_per_round=3,
        without_ms=[1.,1.,1.],with_ms=[1.2,1.3,1.1]) | changes])


def costs(**changes):return RepairMarginalCosts(profile(**changes),identity={'model':'test'})


def test_exact_input_substitute_is_not_unique_and_prefix_cousin_does_not_count():
    p,a=parent(),leaf(stage=24,state=1)
    assert estimate(p,[a]).reason=='exact_substitute'
    a.context=(99,4,5,7)
    assert estimate(p,[a]).protected


def test_exposed_head_is_protected_but_unconfirmed_upstream_is_not():
    p=parent()
    assert estimate(p).protected
    a=parent(stage=8,index=3,token=6,branch=2,parent_branch=p.branch,
        context=p.context+(6,))
    e=estimate(a,[p],committed=2)
    assert not e.protected and e.reason=='unconfirmed_ancestors'
    e=estimate(a,[p],committed=2,q2={p.branch:6,a.branch:7})
    assert e.protected and e.reason=='q2_unique'
    assert not estimate(a,committed=2,q2={a.branch:7}).protected


def test_full_prefix_is_checked_and_ancestor_barrier_cannot_be_saved():
    p=parent(stage=0)
    e=estimate(p,warm=2,cold=4)
    assert e.lead==0 and e.barrier==4 and not e.protected
    a=parent(index=3,branch=2,token=6,parent_branch=p.branch,context=(999,5,6))
    with pytest.raises(RuntimeError,match='prefix'):estimate(a,[p],committed=2)


def test_conditional_tail_requires_actual_owner_q2_not_a_ranked_token():
    p,a=parent(),leaf(stage=8,state=0,first_token=11)
    assert not estimate(a,[p],token=11).protected
    assert estimate(a,[p],token=11,q2={p.branch:a.token}).protected


def test_cost_is_paired_measured_difference_and_has_no_width_interpolation():
    c=costs()
    assert c.lookup(normal=3,tree=0,prefix=3)==pytest.approx((1.,.3))
    assert c.lookup(normal=4,tree=0,prefix=3) is None
    assert c.lookup(normal=3,tree=0,prefix=5) is None
    assert c.lookup(normal=3,tree=4,prefix=3) is None


@pytest.mark.parametrize('change', [dict(live_state_restored_exact=False),dict(rounds=1),
    dict(samples_per_round=1),dict(with_ms=[1.,float('nan'),1.]),dict(prefix_upper=3),
    dict(without_ms=[1.,1.]),dict(normal_without=0),dict(tree=4)])
def test_invalid_or_unrestored_costs_fail_closed(change):
    with pytest.raises(ValueError):costs(**change)


def test_cost_identity_is_checked():
    with pytest.raises(ValueError,match='identity'):
        RepairMarginalCosts(profile(),identity={'model':'different'})


def test_fixed_ordinary_probe_restores_all_K_destinations_but_does_not_hide_input_corruption():
    from test_joint_core_cost_probe import fixture
    graph,_,_,buffers=fixture()
    n,K=2,2
    stride=(payload_size(n)+7)//8*8
    packed=torch.zeros(K*stride,dtype=torch.uint8)
    for offset in range(K):
        rows,original=payload_views(packed[offset*stride:offset*stride+payload_size(n)],n)
        rows[MetadataRow.REQUEST]=torch.tensor([1+offset*3,2+offset*3])
        original.fill_(4)
    shape=NS(payload=packed,metadata_stride=stride)
    scratch=torch.ones(n,3)
    graph.model_runner.model.cuda_graph_inputs=lambda _: (scratch,None)
    prepared=NS(shape=shape,reserved=[4,5,6,7],views=[
        [NS(req_pool_idx=1),NS(req_pool_idx=2)],[NS(req_pool_idx=4),NS(req_pool_idx=5)]])
    saved=FixedOrdinaryState(NS(graph=graph,stride=K),prepared,[0,2])
    digest=saved.digest()
    graph.model_runner.req_to_token_pool.req_to_token[saved.row_ids]=0
    graph.decode_slots.allocation_cursor.fill_(44)
    for bank,_ in saved.banks:bank[saved.state_ids]=0
    for buffer in buffers:buffer[saved.kv_ids]=0
    saved.restore()
    assert saved.digest()==digest
    shape.payload.zero_()
    saved.restore()
    assert saved.digest()!=digest


def test_probe_native_equivalence_required_not_only_state_restoration():
    with pytest.raises(ValueError):costs(private_full_matches_native=False)


def test_private_K_capture_inputs_metadata_and_attention_do_not_alias_production(monkeypatch):
    from sglang_recurrent.loopspec import repair_marginal_probe as module
    from sglang.srt.model_executor.runner_backend import full_cuda_graph_backend as backend_module
    monkeypatch.setattr(backend_module,'FullCudaGraphBackend',lambda graph:NS(graph=graph))
    monkeypatch.setattr(module,'private_triton_backend',lambda src:NS(scratch=src.scratch.clone()))
    names=('input_ids','positions','req_pool_indices','seq_lens','out_cache_loc',
        'mapping_parent_req_pool_indices','mapping_copy_lens','state_input_slots','state_output_slots')
    native_inputs=(torch.ones(2,3),torch.ones(2,3)*2)
    model=NS(cuda_graph_inputs=lambda width:native_inputs)
    graph=NS(**{name:torch.arange(4) for name in names},
        recurrent_hidden_bank=torch.ones(4,3),recurrent_injected_bank=torch.ones(4,3),
        attn_backend=NS(scratch=torch.ones(8)),causal_group_attn_backend=None,
        recurrent_metadata_banks={('recurrent',2):torch.ones(32)},
        recurrent_metadata_initialized={('recurrent',2)},model_runner=NS(model=model))
    class FakeCycle:
        def _capture(self,width):self.shapes[width]=NS()
    source=FakeCycle();source.graph,source.stride,source.causal,source.carry=graph,2,True,True
    source.shapes={2:NS()}
    target=private_ordinary_cycle(source)
    for name in names:assert getattr(target.graph,name).data_ptr()!=getattr(graph,name).data_ptr()
    assert target.graph.attn_backend.scratch.data_ptr()!=graph.attn_backend.scratch.data_ptr()
    assert target.graph.recurrent_metadata_banks[('recurrent',2)].data_ptr()!=graph.recurrent_metadata_banks[('recurrent',2)].data_ptr()
    assert target.graph.recurrent_hidden_bank is graph.recurrent_hidden_bank
    assert target.graph.recurrent_metadata_initialized is not graph.recurrent_metadata_initialized
    for a,b in zip(target.graph.model_runner.model.cuda_graph_inputs(2),native_inputs):
        assert a.data_ptr()!=b.data_ptr()
    assert graph.model_runner.model.cuda_graph_inputs(2)==native_inputs


def policy(mode='net'):
    p=OrdinaryRepairPolicy(step_size=8,stages=32,second_loop=16,
        mode='top2_critical',min_gain=.0125)
    p.configure_final_gain('audit' if mode=='audit' else 'gate')
    p.configure_head_admission(mode,costs=costs(),probe_interval=8)
    return p


def born(p,a,g):
    assert g.candidates([p],2)==[p]
    assert g.offer(p,[p])==a.token
    g.born(a)


def test_actual_batch_gate_defers_only_unstarted_extra_leaf_without_resetting_progress():
    g=policy();p,a=parent(),leaf();born(p,a,g)
    other=parent(branch=3)
    kept,held=g.filter_unstarted_batch([p,other,a],[p,other,a],committed=2,
        tree=0,prefix=3,supported=lambda w:w in (2,3))
    assert kept==[p,other] and held==[a]
    assert a.stage==0 and not a.q1_repair_parked and a.state is None
    a.stage,a.state=8,123
    assert g.filter_unstarted_batch([p,other,a],[p,other,a],committed=2,
        tree=0,prefix=3,supported=lambda _:True)==([p,other,a],[])


def test_unknown_or_unsupported_cost_cannot_stop_work_and_audit_does_not_schedule():
    for mode,supported,prefix in [('net',False,3),('net',True,10),('audit',True,3)]:
        g=policy(mode);p,a=parent(),leaf();born(p,a,g)
        other=parent(branch=3)
        assert g.filter_unstarted_batch([p,other,a],[p,other,a],committed=2,
            tree=0,prefix=prefix,supported=lambda _:supported)==([p,other,a],[])


def test_required_producer_and_main_input_cannot_be_deferred():
    g=policy();p,a=parent(),leaf();born(p,a,g)
    child=leaf(branch=3,index=4,parent_branch=a.branch,context=a.context+(7,))
    assert g.filter_unstarted_batch([p,a,child],[p,a,child],committed=2,
        tree=0,prefix=3,supported=lambda _:True)==([p,a,child],[])
    a.q1_repair_dormant=False
    assert g.filter_unstarted_batch([p,a,child],[p,a,child],committed=2,
        tree=0,prefix=3,supported=lambda _:True)==([p,a,child],[])


def test_protection_overrides_coarse_negative_class_only_for_this_full_input():
    g=policy('lead');p=parent()
    e=PrewarmEstimate(7,.001,4,5)
    d=g.final_gain.decide(p,e,committed=2,q2=None)
    h=g.final_gain.groups[d.group]
    h.update(settled=100,predicted_gain=100,saved_cycles=0)
    assert g.candidates([p],2)==[p]
    assert g.head_admission.counts['class_gate_overrides']==1
    assert g._final_decisions[p.branch].launch


def test_input_specific_final_receipt_records_actual_rejection_wait_not_local_rank():
    g=policy('lead');g.head_admission.records=[]
    p,a=parent(),leaf();born(p,a,g)
    a.stage,a.state=24,4
    g.final_gain.progress([a],final_ready=set(),cycle=3)
    g.final_gain.selected(p,a,cycle=3)
    g.head_admission.selected(p,a,cycle=3)
    g.committed(a,11,cycle=4)
    record=g.head_admission.records[0]
    assert record['ordered_rejection'] and record['protected']
    assert record['parent_context']==list(p.context)
    assert record['actual_wait']==1 and record['saved_cycles_proxy']==3
    g.retain([])
    assert not g.head_admission.inputs and not g.head_admission.selected_inputs


@pytest.mark.parametrize('S,K,Q',[(4,1,2),(12,2,4),(24,3,12),(32,8,16),(32,4,16),(64,4,32)])
@pytest.mark.parametrize('mode',['audit','lead','net'])
def test_complete_target_roles_and_final_output_across_loop_schedules(S,K,Q,mode):
    control=GainExecutor(S,K,Q,mode='top2_critical',span=2,min_gain=.025)
    tested=GainExecutor(S,K,Q,mode='top2_critical',span=2,min_gain=.025)
    g=tested._ordinary_repair
    g.configure_final_gain('audit' if mode=='audit' else 'gate')
    g.configure_head_admission(mode,costs=costs())
    expected=continue_pipelined(1,65,control,initial_context=(90,))
    actual=continue_pipelined(1,65,tested,initial_context=(90,))
    assert actual==expected
    if mode=='audit':
        assert tested.roles==control.roles
        assert tested.birth_tokens==control.birth_tokens
        assert tested.work_rows==control.work_rows
        assert tested.metrics==control.metrics


@pytest.mark.parametrize('S,K,Q',[(4,1,2),(12,2,4),(24,3,12),(32,8,16),(32,4,16),(64,4,32)])
def test_production_ready_batch_hook_really_defers_and_q2_final_still_finish_all_roles(S,K,Q):
    reference=GainExecutor(S,K,Q,mode='top2_critical',span=2,min_gain=.025)
    tested=GainExecutor(S,K,Q,mode='top2_critical',span=2,min_gain=.025)
    g=tested._ordinary_repair
    table=profile()
    table['costs']=[{**table['costs'][0], 'normal_without':width,'prefix_upper':prefix,
        'with_ms':[100.,100.,100.]}
        for width in range(1,32) for prefix in (1,2,4,8,16,32,64,128)]
    g.configure_final_gain('gate')
    g.configure_head_admission('net',costs=RepairMarginalCosts(table,identity={'model':'test'}))
    tested.request=NS(runner=NS(decode_cuda_graph_runner=NS(
        raven_ordinary_core_k=NS(shapes=dict.fromkeys(range(1,33)),marginal_probe=None))))
    expected=continue_pipelined(1,65,reference,initial_context=(90,))
    actual=continue_pipelined(1,65,tested,initial_context=(90,))
    assert actual==expected==list(range(1,66))
    assert tested.final_ids==reference.final_ids
    assert g.head_admission.counts['deferred']>0
    assert not g.final_gain.pending and not g.head_admission.inputs
    assert not g.head_admission.selected_inputs


def test_metadata_subset_preserves_roles_and_remaps_virtual_parents():
    rows=torch.zeros((8,4),dtype=torch.int64)
    rows[MetadataRow.PARENT_REQUEST]=torch.tensor([7,-1,9,-3])
    result,original=subset_metadata(rows,torch.tensor([4,5,6,7]),[0,2,3])
    assert result[MetadataRow.PARENT_REQUEST].tolist()==[7,9,-2]
    assert original.tolist()==[4,6,7]
    with pytest.raises(ValueError,match='producer'):
        subset_metadata(rows,torch.ones(4),[0,1,3])


def test_benchmark_keeps_target_budget_and_never_labels_diagnostics_as_tps():
    sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
    b=importlib.import_module('benchmark_repair_head_cost')
    choices=b.specs(Path('models/huginn-0125'),profile=Path('/tmp/measure.json'))
    assert len(choices)==7
    assert all(s['K']==8 and s['second']==16 for s in choices)
    assert all(s['nodes']==8 and s['depth']==6 for s in choices[1:])
    assert all(b.DIR not in s['env'] for s in choices)
    diagnostic=b.specs(Path('models/huginn-0125'),diagnostic=Path('/tmp/probe'))
    assert diagnostic[-1]['env'][b.DIR]=='/tmp/probe'
