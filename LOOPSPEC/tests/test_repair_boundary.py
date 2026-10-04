from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.repair_boundary import RepairBoundary
from sglang_recurrent.loopspec.ordinary_repair import OrdinaryRepairPolicy
from sglang_recurrent.loopspec.pipeline import continue_pipelined
from test_ordinary_repair import parent, leaf, RepairExecutor


def policy(mode='both', *, S=32, K=8, Q=16):
    return OrdinaryRepairPolicy(step_size=K, stages=S, second_loop=Q, max_leaves=4,
        mode='top2_critical', span=2, min_gain=.0125, continuation='keep',
        early_successors='spare', boundary=mode)


def test_observed_root_and_tail_have_full_context_not_token_suffix_identity():
    boundary = RepairBoundary('frontier')
    root = parent()
    boundary.observe_tree(root, NS(tokens=(root.token, 6, 8)))
    assert boundary.roles(root) == {'root'}
    tail = parent(index=root.index+2, token=8, context=root.context+(6,8))
    assert boundary.roles(tail) == {'tail'}
    other = parent(context=(80,4,5))
    assert not boundary.roles(other)
    assert not boundary.eligible(other, continuation=False, committed=1)
    assert boundary.eligible(other, continuation=False, committed=other.index)
    assert boundary.eligible(other, continuation=True, committed=1)
    boundary.retain([])
    assert not boundary.metrics()['ordinary_repair_boundary_pending']


def test_same_phase_keeps_actual_alternative_and_its_tail_without_changing_progress():
    p = policy()
    owner = parent(stage=16)
    head = leaf(stage=16, state=100, first_token=11, q1_topk=(11,12),
                q1_repair_computed_causal=True)
    tail = leaf(stage=16, state=101, index=4, branch=3, parent_branch=head.branch,
        token=11, context=head.context+(11,), first_token=12, q1_repair_depth=1,
        q1_repair_computed_causal=True)
    rows = [owner,head,tail]
    p.born(head); p.born(tail)
    p.boundary.observe_tree(owner, NS(tokens=(owner.token,)))
    identity = [(r.stage,r.state,r.context) for r in rows]
    p.observe_q2(owner, owner.first_token, rows)
    assert not head.q1_repair_parked and not tail.q1_repair_parked
    assert identity == [(r.stage,r.state,r.context) for r in rows]
    p.reuse(owner,head.token,rows,kind='final',cycle=3)
    p.committed(head,11); p.retain([])
    m = p.metrics()
    assert m['ordinary_repair_boundary_aligned_preserved'] == 1
    assert m['ordinary_repair_boundary_aligned_final_used'] == 1
    assert not m['ordinary_repair_boundary_unsettled']


@pytest.mark.parametrize('change', [dict(stage=8),dict(state=None),dict(first_token=None),
    dict(q1_repair_computed_causal=False),dict(token=88),dict(context=(999,7))])
def test_unready_or_nonidentical_heads_keep_legacy_parking(change):
    p = policy('aligned')
    owner = parent(stage=16)
    head = leaf(stage=16,state=100,first_token=11,q1_repair_computed_causal=True)
    for key,value in change.items():
        setattr(head,key,value)
    if 'context' in change:
        # The policy's existing ancestry validation must reject corruption.
        p.boundary.observe_tree(owner,NS(tokens=(owner.token,)))
        with pytest.raises(RuntimeError,match='prefix|identity'):
            p.born(head); p.observe_q2(owner,6,[owner,head])
        return
    if 'token' in change:
        head.context=owner.context+(head.token,)
    p.born(head)
    p.boundary.observe_tree(owner,NS(tokens=(owner.token,)))
    p.observe_q2(owner,6,[owner,head])
    assert head.q1_repair_parked
    p.retain([])
    assert not p.metrics()['ordinary_repair_boundary_aligned_preserved']


def test_completed_receipt_removes_python_row_order_from_q2_parking():
    p=policy('aligned')
    owner=parent(stage=16)
    head=leaf(stage=8,state=100,first_token=11,q1_repair_computed_causal=True)
    p.born(head); p.boundary.observe_tree(owner,NS(tokens=(owner.token,)))
    p.observe_q2(owner,6,[owner,head],completed_stages={head.branch:16})
    assert not head.q1_repair_parked and head.stage==8  # Never fake advancement.
    p.retain([])
    m=p.metrics()
    assert m['ordinary_repair_boundary_aligned_preserved']==m['ordinary_repair_boundary_aligned_pruned']==1


@pytest.mark.parametrize('S,K,Q',[(32,8,16),(32,8,24),(24,3,12),(12,2,4)])
@pytest.mark.parametrize('mode',['frontier','aligned','both'])
@pytest.mark.parametrize('eos',[False,True])
def test_final_ids_roles_and_lifecycle_across_loop_schedules(S,K,Q,mode,eos):
    class Executor(RepairExecutor):
        def __init__(self,boundary):
            super().__init__(S,K,Q,mode='top2_critical',span=2,min_gain=.0125)
            self._ordinary_repair=OrdinaryRepairPolicy(step_size=K,stages=S,second_loop=Q,
                mode='top2_critical',span=2,min_gain=.0125,continuation='keep',
                early_successors='spare',boundary=boundary)

        def forward(self,lanes):
            results=super().forward(lanes)
            for row in lanes:
                if row.stage+K==K and not row.q1_repair_dormant and self._ordinary_repair.boundary:
                    self._ordinary_repair.boundary.observe_tree(row,NS(tokens=(row.token,)))
            return results

        def should_stop(self,ids):
            return eos and len(ids)>=29

    native,candidate=Executor('off'),Executor(mode)
    assert continue_pipelined(1,65,candidate,initial_context=(90,))==(
        continue_pipelined(1,65,native,initial_context=(90,)))
    assert native.final_ids==candidate.final_ids
    m=candidate._ordinary_repair.metrics()
    assert not m['ordinary_repair_boundary_pending'] and not m['ordinary_repair_boundary_unsettled']
    assert m['ordinary_repair_early_active_peak']<=4 and m['ordinary_repair_early_resident_peak']<=8
    assert m['ordinary_repair_births']==m['ordinary_repair_final_used']+m['ordinary_repair_pruned_or_unconsumed']


@pytest.mark.parametrize('change',[dict(mode='top2'),dict(early_successors='off'),
    dict(continuation='off'),dict(boundary='invalid')])
def test_boundary_fails_closed_on_unsupported_configuration(change):
    kwargs=dict(step_size=8,stages=32,second_loop=16,mode='top2_critical',span=2,
                early_successors='spare',continuation='keep',boundary='both')
    with pytest.raises(ValueError):
        OrdinaryRepairPolicy(**(kwargs|change))
