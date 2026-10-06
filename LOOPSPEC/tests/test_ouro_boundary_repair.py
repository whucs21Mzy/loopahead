"""Boundary work cannot change ancestry, recurrence roles or FINAL authority."""
from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.ouro_boundary_repair import OuroBoundaryRepairPolicy
from sglang_recurrent.loopspec.pipeline import (
    PipelineLane, _birth_ordinary_repairs, continue_pipelined)
from test_ordinary_repair import RepairExecutor


def root(**changes):
    args = dict(stage=1, index=2, token=5, state=0, branch=1,
                context=(90,4,5), first_token=6, q1_topk=(6,7,8))
    return PipelineLane(**(args | changes))


def head(**changes):
    args = dict(stage=1, index=3, token=7, state=11, branch=2,
        parent_branch=1, context=(90,4,5,7), origin_stage=0,
        q1_repair_dormant=True, first_token=12, q1_topk=(99,98))
    return PipelineLane(**(args | changes))


def policy(mode='tails'):
    p = OuroBoundaryRepairPolicy(stages=4,step_size=1,second_loop=2,mode=mode)
    p.bind_frontier(2,(90,4,5))
    return p


@pytest.mark.parametrize('mode', ['audit','heads','tails'])
def test_actual_top2_input_does_not_borrow_hidden_or_advance_without_roles(mode):
    p, r = policy(mode), root()
    rows, parents = [r], {1:None}
    ex = NS(schedule=NS(max_rows=64,proposal_stage=0),_ordinary_repair=p)
    branch = _birth_ordinary_repairs(ex,rows,parents,2,20,2,committed_context=(90,4,5))
    if mode == 'audit':
        assert branch == 2 and rows == [r] and not p.receipts
        assert p.counts['boundary_audit_offers'] == 1
    else:
        assert branch == 3
        child = rows[-1]
        assert child.token == 7 and child.context == (90,4,5,7)
        assert child.state is None and child.stage == 0
        assert child.parent_branch == 1 and child.q1_repair_dormant
        assert p.receipts[2] == (3,7,(90,4,5,7))


@pytest.mark.parametrize('change', [
    {'state':None}, {'stage':0}, {'first_token':None}, {'stage':4},
    {'index':3,'context':(90,4,5,5)}, {'context':(99,4,5)},
    {'context':(90,4,6)}, {'q1_repair_dormant':True}])
def test_only_real_own_context_q1_at_authoritative_boundary_is_admitted(change):
    p = policy()
    assert p.candidates([root(**change)],2) == []


def test_tree_tail_is_a_real_boundary_not_a_distant_speculative_root():
    p = policy('heads')
    r = root(q1_continuation_inputs=5)
    assert p.candidates([r],2) == [r]
    assert p.offer(r,[r]) == 7
    assert p.counts['boundary_tree_tail_offers'] == 1


@pytest.mark.parametrize('mode', ['audit','heads','tails'])
def test_tail_comes_from_actual_head_q1_not_automaton_or_topk_zero(mode):
    p, owner, child = policy(mode), root(stage=2), head()
    p.born(child)
    owner.q1_repair_offered = True
    p.observe_q2(owner,6,[owner,child])
    assert not child.q1_repair_parked  # FINAL may reverse q2; keep the lead.
    choices = p.candidates([owner,child],2)
    if mode == 'heads':
        assert choices == []
    else:
        assert choices == [child]
        assert p.offer(child,[owner,child]) == (None if mode == 'audit' else 12)


@pytest.mark.parametrize('fault', ['receipt','parent','index','context','q1_rank'])
def test_tail_requires_complete_ancestry_and_immutable_q1_input(fault):
    p, owner, child = policy(), root(stage=2), head()
    p.born(child)
    owner.q1_repair_offered = True
    if fault == 'receipt':
        p.receipts[child.branch] = (3,7,(99,7))
    elif fault == 'parent':
        child.parent_branch = 99
    elif fault == 'index':
        child.index = 4
    elif fault == 'context':
        child.context = (99,4,5,7)
    else:
        owner.q1_topk = (6,8,9)
    assert p.candidates([owner,child],2) == []


def test_existing_exact_progress_prevents_a_duplicate_stage_zero_repair():
    p, owner = policy('heads'), root()
    existing = head(stage=2,q1_repair_dormant=False)
    assert not p.candidates([owner,existing],2)
    assert p.counts['critical_already_live_skips'] == 1


def test_final_reuse_preserves_actual_hidden_and_stage_then_cleans_receipt():
    p, owner = policy(), root(stage=3)
    child, advanced = head(), head(branch=3,stage=3,state=88)
    p.born(child); p.born(advanced)
    p.observe_q2(owner,6,[owner,child,advanced])
    selected = p.reuse(owner,7,[child,advanced],kind='final',cycle=4)
    assert selected is advanced and advanced.stage == 3 and advanced.state == 88
    assert not advanced.q1_repair_dormant and not advanced.q1_repair_parked
    assert p.counts['final_stage_3'] == 1
    p.committed(advanced,12)
    p.retain([])
    assert p.counts['births'] == p.counts['final_used'] + p.counts['pruned_or_unconsumed']
    assert not p.receipts and not p.q2_tokens and p.frontier_index is None


def test_current_committed_context_must_be_supplied_and_never_rewritten():
    p = policy()
    ex = NS(_ordinary_repair=p)
    with pytest.raises(RuntimeError,match='complete committed context'):
        _birth_ordinary_repairs(ex,[],{},2,20,2)
    with pytest.raises(RuntimeError,match='authoritative frontier'):
        p.candidates([root()],3)
    with pytest.raises(RuntimeError,match='backwards'):
        p.bind_frontier(1,(90,4))
    with pytest.raises(RuntimeError,match='authoritative prefix'):
        p.bind_frontier(2,(99,4,5))
    with pytest.raises(RuntimeError,match='authoritative prefix'):
        p.bind_frontier(3,(99,4,5,7))
    p.bind_frontier(3,(90,4,5,7))
    with pytest.raises(ValueError,match='complete committed'):
        p.bind_frontier(4,(4,5,7))


class BoundaryExecutor(RepairExecutor):
    def __init__(self,*schedule,mode):
        super().__init__(*schedule,mode='shadow')
        stages,stride,second = schedule
        self._ordinary_repair = OuroBoundaryRepairPolicy(stages=stages,
            step_size=stride,second_loop=second,mode=mode)


@pytest.mark.parametrize('schedule',[(4,1,2),(8,1,4),(12,2,4),(32,8,16)])
@pytest.mark.parametrize('mode',['audit','heads','tails'])
@pytest.mark.parametrize('stop_at',[None,19])
def test_ordered_final_outputs_and_no_skipped_or_repeated_core_roles(schedule,mode,stop_at):
    baseline = RepairExecutor(*schedule,mode='shadow')
    actual = BoundaryExecutor(*schedule,mode=mode)
    if stop_at is not None:
        baseline.should_stop = actual.should_stop = lambda ids: len(ids)>=stop_at
    expected = continue_pipelined(1,65,baseline,initial_context=(90,))
    result = continue_pipelined(1,65,actual,initial_context=(90,))
    assert result == expected == list(range(1,(stop_at or 65)+1))
    assert actual.final_ids == baseline.final_ids
    assert not actual._ordinary_repair.receipts and not actual._ordinary_repair.q2_tokens
    assert actual._ordinary_repair.frontier_index is None
    counts = actual._ordinary_repair.counts
    assert counts['births'] == counts['final_used'] + counts['pruned_or_unconsumed']
    assert not counts['q2_parked']
    if mode == 'audit':
        assert actual.metrics == baseline.metrics and actual.roles == baseline.roles
        assert actual.work_rows == baseline.work_rows and not actual.birth_tokens


@pytest.mark.parametrize('S,K,Q',[(4,1,2),(8,1,4),(12,2,4),(32,8,16)])
def test_policy_uses_schedule_not_hardcoded_four_ouro_recursions(S,K,Q):
    p = OuroBoundaryRepairPolicy(stages=S,step_size=K,second_loop=Q)
    assert (p.critical.stages,p.critical.step,p.critical.second) == (S,K,Q)


def test_costly_scope_preserves_actual_q1_tail_and_advanced_suffix_not_just_many_cold_rows():
    p=OuroBoundaryRepairPolicy(stages=4,step_size=1,second_loop=2,scope='costly')
    p.bind_frontier(2,(90,4,5))
    owner=root()
    first=PipelineLane(1,3,6,state=8,branch=8,parent_branch=1,
        context=owner.context+(6,),first_token=9)
    second=PipelineLane(1,4,9,state=9,branch=9,parent_branch=8,
        context=first.context+(9,),first_token=10)
    assert p.candidates([owner],2)==[]
    cold_first=PipelineLane(0,3,6,branch=8,parent_branch=1,
        context=owner.context+(6,),first_token=9)
    cold_second=PipelineLane(0,4,9,branch=9,parent_branch=8,
        context=first.context+(9,),first_token=10)
    assert p.candidates([owner,cold_first,cold_second],2)==[]
    assert p.candidates([owner,first,second],2)==[owner]
    assert p.offer(owner,[owner,first,second])==7
    owner=root(q1_continuation_inputs=3)
    assert p.candidates([owner],2)==[owner]
    assert p.offer(owner,[owner])==7


def test_costly_scope_still_checks_all_exact_children_outside_its_admission_set():
    p=OuroBoundaryRepairPolicy(stages=4,step_size=1,second_loop=2,scope='costly')
    p.bind_frontier(2,(90,4,5))
    owner=root(q1_continuation_inputs=3)
    already=head(stage=3,q1_repair_dormant=False)
    assert p.candidates([owner,already],2)==[]
    assert p.counts['critical_already_live_skips']==1


def test_boundaries_record_birth_to_final_or_pruning_without_tensor_ownership():
    p=policy('heads')
    owner=root(q1_continuation_inputs=3)
    rows=[owner]
    ex=NS(schedule=NS(max_rows=64,proposal_stage=0),_ordinary_repair=p)
    _birth_ordinary_repairs(ex,rows,{1:None},2,20,2,committed_context=owner.context)
    assert p.counts['boundary_tree_tail_births']==1
    p.committed(rows[-1],12)
    assert p.counts['boundary_tree_tail_final_used']==1
    p.retain([])
    assert p.metrics()['ordinary_repair_boundary_source_unsettled']==0


def test_invalid_boundary_scope_fails_closed():
    with pytest.raises(ValueError,match='frontier/costly'):
        OuroBoundaryRepairPolicy(stages=4,step_size=1,second_loop=2,scope='suffix_only')


@pytest.mark.parametrize('mode',['off','invalid'])
def test_invalid_explicit_enabled_mode(mode):
    with pytest.raises(ValueError,match='audit/heads/tails'):
        OuroBoundaryRepairPolicy(stages=4,step_size=1,second_loop=2,mode=mode)


class FirstCorrectionExecutor(BoundaryExecutor):
    @staticmethod
    def predictions(token,index):
        # q1 AND q2 miss the initial confirmed root; only its FINAL unlocks
        # top-2. All subsequent real inputs have reliable own-q1 readouts.
        target=token+1
        early=target+10 if index==1 else target
        return target,early,early


@pytest.mark.parametrize('mode',['heads','tails'])
def test_real_first_rejection_reuses_warm_hidden_and_unlocks_actual_successor(mode):
    base=FirstCorrectionExecutor(4,1,2,mode='audit')
    opt=FirstCorrectionExecutor(4,1,2,mode=mode)
    assert continue_pipelined(1,65,opt,initial_context=(90,)) == continue_pipelined(
        1,65,base,initial_context=(90,)) == list(range(1,66))
    counts=opt._ordinary_repair.counts
    assert counts['final_reused'] and counts['root_final_used']
    assert counts['final_stage_3']  # No cold restart after ordered FINAL.
    assert opt.metrics['pipeline_cycles'] < base.metrics['pipeline_cycles']
    if mode=='tails':
        assert counts['continuation_final_used']
        assert opt._ordinary_repair.wavefront.counts['followed_rows']
