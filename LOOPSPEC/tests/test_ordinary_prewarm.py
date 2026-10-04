from collections import Counter
from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.ordinary_prewarm import CriticalPrewarm
from sglang_recurrent.loopspec.ordinary_repair import OrdinaryRepairPolicy
from sglang_recurrent.loopspec.pipeline import _birth_ordinary_repairs, continue_pipelined
from test_ordinary_repair import parent, leaf, RepairExecutor


def estimator(stages=32, step=8, second=16, gain=.05, q2=None):
    return CriticalPrewarm(stages=stages, step_size=step, second_loop=second,
        counts=Counter(), q2_tokens={} if q2 is None else q2, min_gain=gain)


@pytest.mark.parametrize('S,K,Q', [(32,8,None), (32,8,16), (32,8,24),
                                  (24,3,12), (12,2,4), (4,1,2)])
def test_completion_deadline_generalizes_to_total_loops_and_k(S,K,Q):
    p = parent(stage=K)
    e = estimator(S,K,Q,gain=0).estimate(p,7,[p])
    assert e.warm_cycles == S//K
    assert e.cold_cycles == S//K + ((Q if Q else S)-K)//K
    assert e.lead >= 1 and e.gain == pytest.approx(.08*e.lead)
    assert not e.reason


@pytest.mark.parametrize('stage',[0,8,24])
def test_existing_exact_successor_already_has_at_least_the_new_rows_progress(stage):
    p,a = parent(),leaf(stage=stage)
    e = estimator().estimate(p,7,[p,a])
    assert e.reason == 'already_live' and e.lead == 0
    a.context = (999,7)  # Same token alone is not substitutable work.
    assert estimator().estimate(p,7,[p,a]).reason == ''


def test_q2_agreement_suppresses_low_yield_tail_but_late_q2_has_one_cycle_window():
    owner = parent(stage=16)
    a = leaf(stage=8,state=2,first_token=11,q1_topk=(11,12))
    negative = estimator(q2={owner.branch: owner.first_token}).estimate(a,11,[owner,a])
    assert negative.reason == 'risk' and negative.lead == 2
    assert negative.risk == pytest.approx(.01*.86)
    early = estimator(second=24).estimate(a,11,[owner,a])
    assert early.reason == '' and early.lead == 1
    assert early.risk == pytest.approx(.08*.86)
    already_selected = estimator(q2={owner.branch:a.token}).estimate(a,11,[owner,a])
    assert already_selected.reason == 'no_lead'


@pytest.mark.parametrize('fault',['index','context','cycle','unready'])
def test_ancestor_identity_and_role_readiness_gate(fault):
    owner=parent(stage=16)
    a=leaf(stage=8,first_token=11,q1_topk=(11,12))
    if fault=='index': a.index += 1
    elif fault=='context': a.context=(999,7)
    elif fault=='cycle': owner.parent_branch=a.branch
    else: owner.stage=0
    e=estimator(second=24).estimate(a,11,[owner,a])
    assert e.reason in ('prefix','dependency') and e.lead==0


def test_rejection_counts_are_final_only_and_rank_is_not_confidence():
    policy=OrdinaryRepairPolicy(step_size=8,mode='top2_critical',span=2,stages=32,second_loop=24)
    canonical=parent(branch=1)
    abandoned=parent(branch=2)
    policy.observe_q2(canonical,canonical.first_token,[])
    policy.observe_q2(abandoned,7,[])
    policy.committed(canonical,7)
    policy.retain([])
    assert policy.counts['canonical_top2_compared']==1
    assert policy.counts['canonical_top2_matched']==1
    assert policy.counts['canonical_top2_q2_agreed_compared']==1
    assert policy.counts['canonical_top2_q2_agreed_matched']==1
    assert policy.critical.q2 is policy.q2_tokens and not policy.critical.q2
    assert not policy.metrics()['ordinary_repair_critical_unsettled']


def test_deferred_candidate_can_become_reliable_later_without_faking_state():
    policy=OrdinaryRepairPolicy(step_size=8,mode='top2_critical',span=2,stages=32,second_loop=24)
    owner=parent(stage=0)
    a=leaf(stage=8,state=55,first_token=11,q1_topk=(11,12),q1_repair_dormant=False)
    assert policy.candidates([owner,a],1)==[]
    assert not a.q1_repair_offered and a.state==55 and a.stage==8
    # Real upstream role progress and actual readout improve the same input's
    # scheduling opportunity; the policy itself never writes a state/stage.
    owner.stage=16
    policy.observe_q2(owner,a.token,[owner,a])
    a.stage=16
    assert a in policy.candidates([owner,a],1)
    ex=NS(schedule=NS(max_rows=64,proposal_stage=7),_ordinary_repair=policy)
    rows=[owner,a]
    assert _birth_ordinary_repairs(ex,rows,{a.branch:owner.branch},3,20,1)==4
    child=rows[-1]
    assert child.token==12 and child.context==a.context+(12,)
    assert child.stage==0 and child.state is None
    assert policy.counts['critical_late_births']==1
    policy.retain([])
    assert policy.metrics()['ordinary_repair_critical_unsettled']==0


def test_same_budget_has_no_static_root_reservation_and_capacity_can_retry():
    policy=OrdinaryRepairPolicy(step_size=8,max_leaves=4,mode='top2_critical',span=2,
        stages=32,second_loop=16,min_gain=0)
    roots=[parent(branch=i,context=(90,i,5)) for i in range(1,5)]
    ex=NS(schedule=NS(max_rows=64,proposal_stage=7),_ordinary_repair=policy)
    rows=list(roots)
    assert _birth_ordinary_repairs(ex,rows,{},10,20,1)==14
    assert policy.counts['root_births']==4 and not policy.counts['root_reserve_skips']
    new=parent(branch=99)
    assert new in policy.candidates([*rows,new],1)
    assert policy.offer(new,rows) is None and not new.q1_repair_offered
    policy.retain([])
    assert policy.counts['births']==policy.counts['pruned_or_unconsumed']


@pytest.mark.parametrize('schedule',[(32,8,None),(32,8,16),(32,8,24),(24,3,12),(12,2,4)])
@pytest.mark.parametrize('gain',[0,.025,.05,.1,10])
def test_final_fallback_and_q2_correction_preserve_output_and_all_core_roles(schedule,gain):
    base=RepairExecutor(*schedule,span=1)
    opt=RepairExecutor(*schedule,mode='top2_critical',span=2,min_gain=gain)
    assert continue_pipelined(1,65,opt,initial_context=(90,))==continue_pipelined(
        1,65,base,initial_context=(90,))==list(range(1,66))
    assert opt.final_ids==base.final_ids
    c=opt._ordinary_repair.counts
    assert c['births']==c['final_used']+c['pruned_or_unconsumed']
    assert c['critical_births']==c['births']
    assert c['critical_estimated_lead_cycles']>=c['births']
    assert not opt._ordinary_repair.receipts and not opt._ordinary_repair.q2_tokens
    assert not opt._ordinary_repair._admitted_plans


@pytest.mark.parametrize('S,K,Q,gain',[(32,0,16,.05),(8,8,None,.05),(31,8,16,.05),
    (32,8,8,.05),(32,8,32,.05),(32,8,17,.05),(32,8,16,-1),
    (32,8,16,float('nan')),(32,8,16,float('inf'))])
def test_invalid_estimates_fail_before_scheduling(S,K,Q,gain):
    with pytest.raises(ValueError,match='critical repair'):
        estimator(S,K,Q,gain)


@pytest.mark.parametrize('stop',[9,24])
@pytest.mark.parametrize('second',[None,16,24])
def test_normal_early_stop_closes_preheated_and_deferred_receipts(stop,second):
    class EarlyEOS(RepairExecutor):
        def should_stop(self,output_ids):
            return len(output_ids)>=stop
    base=EarlyEOS(32,8,second)
    opt=EarlyEOS(32,8,second,mode='top2_critical',span=2,min_gain=.025)
    assert continue_pipelined(1,64,opt,initial_context=(90,))==continue_pipelined(
        1,64,base,initial_context=(90,))==list(range(1,stop+1))
    metrics=opt._ordinary_repair.metrics()
    assert metrics['ordinary_repair_canonical_positions']==stop-1
    assert metrics['ordinary_repair_unsettled']==0
    assert metrics['ordinary_repair_q2_unsettled']==0
    assert metrics['ordinary_repair_critical_unsettled']==0
    assert not opt._ordinary_repair._plans and not opt._ordinary_repair._offered_plans
