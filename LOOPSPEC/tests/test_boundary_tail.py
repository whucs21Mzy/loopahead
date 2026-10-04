from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.ordinary_repair import OrdinaryRepairPolicy
from test_ordinary_repair import parent, leaf


def setup(mode='spare', *, stages=32, step=8, second=16):
    policy = OrdinaryRepairPolicy(step_size=step, stages=stages, second_loop=second,
        mode='top2_critical', span=2, min_gain=.025, continuation='keep',
        early_successors='spare', boundary='aligned', boundary_q2_support=2,
        boundary_tail=mode)
    owner = parent(stage=second, q2_topk=(6, 7))
    head = leaf(stage=second, state=100, first_token=11, q1_topk=(11, 12),
                q1_repair_computed_causal=True)
    policy.born(head)
    policy.boundary.observe_tree(owner, NS(tokens=(owner.token,)))
    policy.observe_q2(owner, 6, [owner, head])
    return policy, owner, head


@pytest.mark.parametrize('mode', ['spare', 'first'])
@pytest.mark.parametrize('schedule', [(32, 8, 16), (24, 3, 12), (12, 2, 4)])
def test_preserved_actual_head_can_birth_real_q1_tail_before_final(mode, schedule):
    p, owner, head = setup(mode, stages=schedule[0], step=schedule[1], second=schedule[2])
    rows = [owner, head]
    assert head in p.candidates(rows, 0)
    before = head.stage, head.state, head.context
    assert p.offer(head, rows) == 11  # Own completed q1, never owner's top-k.
    tail = leaf(index=head.index+1, branch=3, parent_branch=head.branch,
                token=11, context=head.context+(11,), q1_repair_depth=1)
    p.born(tail)
    assert (head.stage, head.state, head.context) == before
    assert tail.state is None and tail.stage == 0  # No guessed progress.
    rows.append(tail)
    p.observe_ordinary_budget(rows)
    p.retain([])
    m = p.metrics()
    assert m['ordinary_repair_boundary_tail_births'] == 1
    assert m['ordinary_repair_boundary_tail_pruned'] == 1
    assert m['ordinary_repair_boundary_tail_pending'] == 0


@pytest.mark.parametrize('change', ['unsupported', 'cold', 'parked', 'existing', 'owner_unready'])
def test_tail_never_relaxes_identity_dependency_existing_child_or_storage_guards(change):
    p, owner, head = setup()
    rows = [owner, head]
    if change == 'unsupported':
        p.boundary.preserved.clear()
    elif change == 'cold':
        head.q1_repair_computed_causal = False
    elif change == 'parked':
        head.q1_repair_parked = True
    elif change == 'existing':
        rows.append(leaf(index=4, branch=3, parent_branch=head.branch, token=11,
                         context=head.context+(11,)))
    else:
        owner.stage = 0
    assert head not in p.candidates(rows, 0)


def test_tail_uses_same_active_cap_and_receipts_close_on_canonical_final():
    p, owner, head = setup()
    rows = [owner, head]
    p.candidates(rows, 0)
    full = [*rows, *(leaf(branch=i, token=i, context=(90, 4, 5, i)) for i in (10, 11, 12))]
    assert p.offer(head, full) is None
    assert p.offer(head, rows) == 11
    tail = leaf(index=4, branch=3, parent_branch=head.branch, token=11,
                context=head.context+(11,), q1_repair_depth=1)
    p.born(tail)
    p.reuse(head, 11, [tail], kind='final', cycle=4)
    p.committed(tail, 12, cycle=5)
    p.retain([])
    m = p.metrics()
    assert m['ordinary_repair_boundary_tail_births'] == m['ordinary_repair_boundary_tail_final_used'] == 1
    assert m['ordinary_repair_boundary_tail_pending'] == 0


@pytest.mark.parametrize('mode', ['wrong', 'spare', 'first'])
def test_invalid_tail_configuration_fails_closed(mode):
    with pytest.raises(ValueError, match='boundary tail'):
        OrdinaryRepairPolicy(step_size=8, stages=32, second_loop=16,
            mode='top2_critical', span=2, continuation='keep', early_successors='spare',
            boundary='frontier', boundary_tail=mode)


@pytest.mark.parametrize('schedule', [(32, 8, 16), (24, 3, 12), (12, 2, 4)])
def test_matching_q2_of_dormant_owner_does_not_mean_grandchild_was_born(schedule):
    S, K, Q = schedule
    p = OrdinaryRepairPolicy(step_size=K, stages=S, second_loop=Q,
        mode='top2_critical', span=3, min_gain=.025, continuation='keep',
        early_successors='spare', boundary='aligned', boundary_q2_support=2,
        boundary_tail='chain')
    owner = parent(stage=Q, q2_topk=(6, 7))
    head = leaf(stage=Q, state=100, first_token=11, q1_topk=(11, 12),
                q1_repair_computed_causal=True)
    tail = leaf(index=4, branch=3, parent_branch=head.branch, stage=K, state=101,
                token=11, context=head.context+(11,), first_token=12,
                q1_topk=(12, 13), q1_repair_depth=1)
    rows = [owner, head, tail]
    p.born(head); p.born(tail)
    p.boundary.observe_tree(owner, NS(tokens=(owner.token,)))
    p.observe_q2(owner, 6, rows)
    p.observe_q2(head, 11, rows)
    assert head.q1_repair_dormant and tail.q1_repair_dormant
    assert p.critical.estimate(tail, 12, rows).reason == 'no_lead'
    assert tail in p.candidates(rows, 0)
    assert p.counts['critical_dormant_q2_tail_windows'] == 1
    assert p.offer(tail, rows) == 12
    grandchild = leaf(index=5, branch=4, parent_branch=3, token=12,
                      context=tail.context+(12,), q1_repair_depth=2)
    p.born(grandchild)
    p.observe_ordinary_budget([*rows, grandchild])
    assert grandchild.stage == 0 and grandchild.state is None
    p.retain([])
    m = p.metrics()
    assert m['ordinary_repair_boundary_tail_births'] == m['ordinary_repair_boundary_tail_pruned'] == 1
    assert not m['ordinary_repair_boundary_tail_pending']


def test_dormant_q2_exception_never_applies_to_normal_owner_or_existing_child():
    p, owner, head = setup()
    rows = [owner, head]
    p.q2_tokens[owner.branch] = head.token
    # This owner is not dormant: normal q2 restores the child immediately.
    assert p.critical.estimate(head, 11, rows, allow_dormant_q2=True).reason == 'no_lead'
    owner.q1_repair_dormant = True
    child = leaf(index=4, branch=3, parent_branch=2, token=11,
                 context=head.context+(11,))
    assert p.critical.estimate(head, 11, [*rows, child], allow_dormant_q2=True).reason == 'already_live'
