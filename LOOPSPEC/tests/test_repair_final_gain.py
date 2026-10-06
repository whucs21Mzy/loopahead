import pytest

from sglang_recurrent.loopspec.ordinary_prewarm import PrewarmEstimate
from sglang_recurrent.loopspec.repair_final_gain import RepairFinalGain
from sglang_recurrent.loopspec.pipeline import continue_pipelined
from test_ordinary_repair import parent, leaf, RepairExecutor


def ledger(**kw):
    return RepairFinalGain(**{'stages': 32, 'step_size': 8, **kw})


def birth(p, a, policy, *, committed=2, q2=None, gain=.2):
    d = policy.decide(p, PrewarmEstimate(a.token, gain / 2, 4, 6),
        committed=committed, q2=q2)
    policy.born(a, d)
    return d


@pytest.mark.parametrize('S,K', [(4,1),(12,2),(24,3),(32,8),(32,4)])
def test_credit_is_final_wait_not_progress_and_subtracts_ordinary_q2(S,K):
    g = ledger(stages=S, step_size=K)
    p, a = parent(stage=K), leaf(origin_stage=K-1)
    birth(p,a,g)
    g.observe_q2(p,a.token,cycle=10)
    a.stage, a.state = S-K, 33
    g.progress([a],final_ready=set(),cycle=12)
    g.selected(p,a,cycle=12)
    a.stage = S
    g.progress([a],final_ready={a.branch},cycle=13)
    g.committed(a,11,cycle=13)
    # Stage alone would claim S/K-1 periods; the normal q2 path has already
    # advanced two K periods and must receive exactly that credit.
    assert g.counts['saved_cycles_proxy'] == max(0,S//K-2-1)
    assert g.counts['ordinary_q2_births_credited'] == 1
    assert g.counts['paid_core_steps'] == S
    assert g.counts['actual_wait_cycles'] == 1


def test_large_selected_stage_with_later_stall_has_zero_final_benefit():
    g = ledger()
    p,a = parent(),leaf()
    birth(p,a,g)
    a.stage=24
    g.selected(p,a,cycle=3)
    g.committed(a,11,cycle=8)
    assert g.counts['zero_gain_final_used'] == 1
    assert g.counts['saved_cycles_proxy'] == 0


def test_precomputed_q1_has_no_paid_credit_and_is_available_to_cold_reference():
    g=ledger()
    p,a=parent(),leaf()
    birth(p,a,g)
    a.stage,a.state,a.q1_repair_computed_causal=8,4,True
    g.progress([a],final_ready=set(),cycle=1)
    g.selected(p,a,cycle=1)
    g.committed(a,11,cycle=3)
    assert g.counts['paid_core_steps']==0
    assert g.counts['baseline_wait_cycles']==3
    assert g.counts['saved_cycles_proxy']==1


def test_dormant_q2_and_q2_equals_q1_do_not_manufacture_normal_births():
    for dormant,token in [(True,7),(False,6)]:
        g=ledger();p,a=parent(q1_repair_dormant=dormant),leaf()
        birth(p,a,g)
        g.observe_q2(p,token,cycle=2)
        assert g.pending[a.branch].cold_birth is None


@pytest.mark.parametrize('revival_cycle,selection_cycle',[(5,8),(6,8)])
def test_revived_heads_existing_readouts_credit_the_tails_normal_birth(revival_cycle,selection_cycle):
    from sglang_recurrent.loopspec.pipeline import PipelineLane
    g=ledger();p,a=parent(),leaf()
    birth(p,a,g)
    a.stage,a.state,a.first_token=8,44,11
    tail=PipelineLane(stage=0,index=a.index+1,token=11,branch=3,parent_branch=a.branch,
        context=a.context+(11,),origin_stage=7,q1_repair_dormant=True,q1_repair_depth=1)
    birth(a,tail,g)
    # q2/FINAL activation of the HEAD restores its actual saved readout even
    # without tail prewarming. The tail must not be credited as FINAL-cold.
    g.observe_readout_births(a,cycle=revival_cycle)
    g.selected(a,tail,cycle=selection_cycle)
    g.committed(tail,12,cycle=selection_cycle+1)
    assert g.counts['restored_readout_births_credited']==1
    assert g.counts['saved_cycles_proxy']==max(0,4-(selection_cycle-revival_cycle)-1)


def test_only_ordered_final_pruning_is_negative_training_eos_is_censored():
    g=ledger()
    p,a=parent(),leaf()
    d=birth(p,a,g)
    g.retain([])
    assert g.counts['censored']==1 and not g.groups[d.group]['settled']
    birth(p,a,g)
    g.committed(p,p.first_token,cycle=3)
    assert not g.pending and g.groups[d.group]['pruned']==1
    assert g.groups[d.group]['saved_cycles']==0


def test_distinct_input_probes_not_repeated_cpu_retry_keep_existing_state():
    g=ledger(mode='gate',warmup=1,probe_interval=2,prior_count=1,minimum=.15)
    p,a=parent(),leaf()
    d=birth(p,a,g)
    g.committed(p,p.first_token,cycle=2)
    e=PrewarmEstimate(7,.1,4,6)
    p.branch=3
    first=g.decide(p,e,committed=2,q2=None)
    assert not first.launch
    for _ in range(5):
        assert not g.decide(p,e,committed=2,q2=None).launch
    p.branch=4
    assert g.decide(p,e,committed=2,q2=None).reason=='probe'
    assert not p.q1_repair_offered and p.stage==8 and p.state==0


@pytest.mark.parametrize('fault',['context','token','index','owner'])
def test_full_prefix_receipts_fail_closed(fault):
    g=ledger();p,a=parent(),leaf();birth(p,a,g)
    if fault=='context':a.context=(999,7)
    if fault=='token':a.token=17
    if fault=='index':a.index+=1
    if fault=='owner':a.parent_branch=999
    with pytest.raises(RuntimeError,match='complete identity'):
        g.progress([a],final_ready=set(),cycle=1)


@pytest.mark.parametrize('kw', [dict(mode='wrong'),dict(stages=31),dict(step_size=0),
    dict(minimum=float('nan')),dict(minimum=float('inf')),dict(warmup=0),
    dict(probe_interval=0),dict(prior_count=0)])
def test_invalid_final_gain_settings(kw):
    with pytest.raises(ValueError):ledger(**kw)


class GainExecutor(RepairExecutor):
    def record_committed_final(self,lane,token):
        # The production executor passes the same authoritative cycle.
        super(RepairExecutor,self).record_committed_final(lane,token)
        self._ordinary_repair.committed(lane,token,cycle=self.metrics['pipeline_cycles'])


@pytest.mark.parametrize('S,K,Q',[(4,1,2),(12,2,4),(24,3,12),(32,8,16),(32,4,16)])
@pytest.mark.parametrize('mode',['audit','rank','gate'])
def test_scheduler_keeps_all_target_roles_and_final_ids(S,K,Q,mode):
    control=GainExecutor(S,K,Q,mode='top2_critical',span=2,min_gain=.025)
    tested=GainExecutor(S,K,Q,mode='top2_critical',span=2,min_gain=.025)
    tested._ordinary_repair.configure_final_gain(mode,warmup=2,probe_interval=4)
    expected=continue_pipelined(1,65,control,initial_context=(90,))
    actual=continue_pipelined(1,65,tested,initial_context=(90,))
    assert actual==expected==list(range(1,66))
    assert tested.final_ids==control.final_ids
    g=tested._ordinary_repair.final_gain
    assert not g.pending and not g.attempts and not g.counts['unselected_final']
    assert g.counts['births']==g.counts['settled']+g.counts['censored']
    if mode=='audit':
        assert tested.roles==control.roles
        assert tested.birth_tokens==control.birth_tokens
        assert tested.work_rows==control.work_rows
        assert tested.metrics==control.metrics


def test_final_ready_chain_settles_same_cycle_without_spurious_wait():
    g=ledger();p,a=parent(),leaf();birth(p,a,g)
    g.selected(p,a,cycle=3,final_ready=True)
    g.committed(a,11,cycle=3)
    assert g.counts['actual_wait_cycles']==0
    assert g.counts['saved_cycles_proxy']==4


def test_rank_mode_prioritizes_observed_final_gain_not_raw_top2_rate():
    from sglang_recurrent.loopspec.ordinary_repair import OrdinaryRepairPolicy
    policy=OrdinaryRepairPolicy(step_size=8,mode='top2_critical',stages=32,
        second_loop=16,min_gain=0)
    policy.configure_final_gain('rank',warmup=1,prior_count=1)
    a,b=parent(index=2),parent(branch=2,index=3,context=(90,4,5,6))
    g=policy.final_gain
    # FINAL-settled classes, not logits or tensor reads. Same initial gain.
    da=g.decide(a,PrewarmEstimate(7,.1,4,6),committed=2,q2=None)
    db=g.decide(b,PrewarmEstimate(7,.1,4,6),committed=2,q2=None)
    g.groups[da.group].update(settled=8,predicted_gain=1.6,saved_cycles=0)
    g.groups[db.group].update(settled=8,predicted_gain=1.6,saved_cycles=2)
    assert policy.candidates([a,b],2)==[b,a]


def test_benchmark_isolates_audit_and_keeps_native_and_tree_budget():
    from pathlib import Path
    import sys
    root=Path(__file__).parents[1]
    sys.path.insert(0,str(root/'scripts'))
    from benchmark_repair_final_gain import specs
    arms=specs(root/'models/huginn-0125',preset=root/'configs/raven_huginn_best.json')
    assert 'LOOPSPEC_ORDINARY_REPAIR_FINAL_GAIN' not in arms[0]['env']
    controls=[s for s in arms if s['name'] in ('fusion_reference','fusion_reference_repeat')]
    assert len(controls)==2 and all(s['env']['LOOPSPEC_ORDINARY_REPAIR_FINAL_GAIN']=='off' for s in controls)
    for s in arms[1:]:
        assert (s['K'],s['second'],s['nodes'],s['depth'])==(8,16,8,6)
        assert s['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR']=='top2_critical'
    with pytest.raises(ValueError,match='existing critical repair'):
        specs(root/'models/Raven-Llama-3.2',preset=root/'configs/raven_llama_repair_lean.json')
