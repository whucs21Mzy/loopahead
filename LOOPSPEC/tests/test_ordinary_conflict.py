from dataclasses import replace

import pytest

from sglang_recurrent.loopspec.ordinary_conflict import OrdinaryConflictParking
from sglang_recurrent.loopspec.pipeline import PipelineLane


def frontier(step=8, stages=32):
    root = PipelineLane(2 * step, 1, 1, state=0, branch=0, context=(1,),
                        first_token=2, second_token=7)
    child = PipelineLane(step, 2, 2, state=1, branch=1, parent_branch=0,
                         origin_stage=step - 1, context=(1, 2), first_token=3)
    grandchild = PipelineLane(step, 3, 3, state=2, branch=2, parent_branch=1,
                         origin_stage=step - 1, context=(1, 2, 3), first_token=4)
    tail = PipelineLane(step, 4, 4, state=3, branch=3, parent_branch=2,
                         origin_stage=step - 1, context=(1, 2, 3, 4), first_token=5)
    correction = PipelineLane(0, 2, 7, branch=4, parent_branch=0,
                         origin_stage=2 * step - 1, context=(1, 7))
    return [root, child, grandchild, tail, correction], {0: None, 1: 0, 2: 1, 3: 2, 4: 0}


def policy(step=8, stages=32, **kwargs):
    return OrdinaryConflictParking(stages, step, step - 1, 2 * step - 1, **kwargs)


@pytest.mark.parametrize('step,stages', [(1, 4), (2, 8), (3, 18), (8, 32), (8, 64)])
@pytest.mark.parametrize('mode', ['shadow', 'park_deep'])
def test_deep_policy_preserves_direct_q1_q2_and_does_not_mutate_lanes(step, stages, mode):
    lanes, parents = frontier(step, stages)
    saved = [vars(lane).copy() for lane in lanes]
    audit = policy(step, stages, mode=mode)
    plan = audit.plan(lanes, parents, cycle=1)
    assert plan.candidate_branches == plan.would_hold_branches == {2, 3}
    assert plan.held_branches == ({2, 3} if mode == 'park_deep' else set())
    assert not plan.dependency_branches
    assert [vars(lane) for lane in lanes] == saved
    assert audit.counts['would_hold_core_rows'] == 2 * step
    assert audit.counts['held_core_rows'] == (2 * step if mode == 'park_deep' else 0)


@pytest.mark.parametrize('hold_mode,expected', [('early', set()), ('until_final', {2, 3})])
def test_early_releases_at_parent_final_cycle(hold_mode, expected):
    lanes, parents = frontier()
    audit = policy(mode='park_deep', hold_mode=hold_mode)
    assert audit.plan(lanes, parents, cycle=1).held_branches == {2, 3}
    lanes[0].stage = 24
    # Root and direct child have run, parked rows kept every state.
    lanes[1].stage = 16
    plan = audit.plan(lanes, parents, cycle=2)
    assert plan.held_branches == expected
    assert lanes[2].stage == 8 and lanes[2].state == 2


@pytest.mark.parametrize('change', ['not_observed', 'no_second', 'same_prediction', 'complete', 'missing_state'])
def test_only_observed_distinct_nonfinal_q2_is_a_trigger(change):
    lanes, parents = frontier()
    if change == 'not_observed': lanes[0].stage = 15
    if change == 'no_second': lanes[0].second_token = None
    if change == 'same_prediction': lanes[0].second_token = 2
    if change == 'complete': lanes[0].stage = 32
    if change == 'missing_state': lanes[0].state = None
    assert not policy().plan(lanes, parents, cycle=1).would_hold_branches


@pytest.mark.parametrize('change', ['context', 'index', 'input_token', 'parent_map', 'cycle'])
def test_noncanonical_ancestry_is_not_used_for_parking(change):
    lanes, parents = frontier()
    if change == 'context': lanes[1].context = (9, 2)
    if change == 'index': lanes[1].index += 1
    if change == 'input_token': lanes[0].token = 9
    if change == 'parent_map': parents[1] = 99
    if change == 'cycle': parents[0] = 3; lanes[0].parent_branch = 3
    audit = policy()
    assert not audit.plan(lanes, parents, cycle=1).would_hold_branches
    assert audit.counts['invalid_identity_rows'] > 0


def test_logically_pruned_root_keeps_old_physical_parent_without_losing_conflict():
    lanes, parents = frontier()
    lanes[0].parent_branch = 99  # Physical KV owner from a committed parent.
    audit = policy(mode='park_deep')
    plan = audit.plan(lanes, parents, cycle=1)
    assert plan.held_branches == {2, 3}
    assert audit.counts['invalid_identity_rows'] == 0
    assert lanes[0].parent_branch == 99 and parents[0] is None


def test_logical_root_cannot_hide_a_parent_still_live_in_frontier():
    lanes, parents = frontier()
    lanes[0].parent_branch = 3
    audit = policy()
    assert not audit.plan(lanes, parents, cycle=1).would_hold_branches
    assert audit.counts['invalid_identity_rows'] > 0


def test_nonroot_logical_parent_cannot_silently_replace_physical_lineage():
    lanes, parents = frontier()
    parents[1] = 4
    audit = policy()
    assert not audit.plan(lanes, parents, cycle=1).would_hold_branches
    assert audit.counts['invalid_identity_rows'] > 0


def test_correction_branch_descendants_are_not_q1_parking_targets():
    lanes, parents = frontier()
    lanes[4].stage, lanes[4].state, lanes[4].first_token = 8, 4, 8
    alternate = PipelineLane(8, 3, 8, state=5, branch=5, parent_branch=4,
                            origin_stage=7, context=(1, 7, 8))
    lanes.append(alternate)
    parents[5] = 4
    plan = policy(mode='park_deep').plan(lanes, parents, cycle=1)
    assert plan.held_branches == {2, 3}


@pytest.mark.parametrize('held_arg', ['ids', 'lanes'])
def test_already_held_and_suspended_are_not_counted_as_new_work(held_arg):
    lanes, parents = frontier()
    held = [2] if held_arg == 'ids' else [lanes[2]]
    audit = policy(mode='park_deep')
    plan = audit.plan(lanes, parents, cycle=1, already_held=held)
    assert not plan.would_hold_branches  # Its equal-stage child was already dependent.
    assert audit.counts['would_hold_rows'] == 0
    assert not policy().plan(lanes, parents, cycle=1, suspended=[lanes[0]]).would_hold_branches


def test_dependency_closed_when_parked_row_blocks_uncached_equal_stage_descendant():
    lanes, parents = frontier()
    # Pending cached state is not ordinary core work itself; nevertheless it
    # cannot run ahead against same-stage parked producer KV.
    lanes[3].prefetched_q1 = object()
    audit = policy(mode='park_deep')
    plan = audit.plan(lanes, parents, cycle=1)
    assert plan.held_branches == {2, 3}
    # The uncached/core-eligible direct target is grandchild only.
    assert plan.candidate_branches == {2}
    assert plan.dependency_branches == {3}


@pytest.mark.parametrize('token,reason', [(2, 'q1_selected'), (7, 'q1_rejected'), (9, 'q1_rejected')])
@pytest.mark.parametrize('mode', ['shadow', 'park_deep'])
def test_settle_distinguishes_final_reversal_and_rejection(token, reason, mode):
    lanes, parents = frontier()
    audit = policy(mode=mode)
    audit.plan(lanes, parents, cycle=1)
    assert not any(audit.counts['settled_' + kind + '_rows']
                   for kind in ('q1_selected', 'q1_rejected'))
    audit.settle(lanes[0], token, cycle=3)
    assert audit.counts['settled_' + reason + '_rows'] == 2
    assert audit.counts['settled_' + reason + '_core_rows'] == 16
    assert audit.counts['settled_actual_' + reason + '_rows'] == (2 if mode == 'park_deep' else 0)
    assert not audit.active
    audit.settle(lanes[0], token, cycle=3)
    assert audit.counts['settled_' + reason + '_rows'] == 2


def test_release_after_parent_commit_restores_retained_deep_rows_without_reinitialization():
    lanes, parents = frontier()
    audit = policy(mode='park_deep', hold_mode='until_final')
    audit.plan(lanes, parents, cycle=1)
    audit.settle(lanes[0], 2, cycle=3)
    survivors = lanes[1:4]
    parents = {1: None, 2: 1, 3: 2}
    survivors[0].parent_branch = None
    plan = audit.plan(survivors, parents, cycle=4)
    assert not plan.held_branches
    assert [(lane.stage, lane.state) for lane in survivors] == [(8, 1), (8, 2), (8, 3)]


def test_earlier_ordered_ancestor_rejection_settles_doomed_trigger():
    lanes, parents = frontier()
    for lane in lanes:
        lane.index += 1
        lane.context = (0,) + lane.context
    lanes[0].parent_branch = 10
    parents[0] = 10
    ancestor = PipelineLane(24, 1, 0, state=10, branch=10, context=(0,), first_token=1)
    lanes.append(ancestor)
    parents[10] = None
    audit = policy()
    audit.plan(lanes, parents, cycle=1)
    audit.settle(ancestor, 9, cycle=1)
    assert audit.counts['settled_ancestor_pruned_rows'] == 2
    assert audit.counts['settled_q1_rejected_rows'] == 0
    assert not audit.active


def test_retention_and_close_censor_unresolved_not_claim_success():
    lanes, parents = frontier()
    audit = policy(mode='park_deep')
    audit.plan(lanes, parents, cycle=1)
    audit.retain(lanes[:3])
    assert audit.counts['censored_rows'] == audit.counts['censored_actual_rows'] == 1
    assert len(audit.active) == 1
    audit.close()
    assert audit.counts['censored_rows'] == 2
    assert audit.counts['settled_q1_rejected_rows'] == 0
    assert not audit.active


def test_capacity_is_bounded_and_counters_close():
    lanes, parents = frontier()
    audit = policy(maximum_receipts=1)
    audit.plan(lanes, parents, cycle=1)
    assert len(audit.active) == 1 and audit.counts['capacity_evicted_rows'] == 1
    audit.settle(lanes[0], 7)
    values = audit.metrics()
    assert values['ordinary_conflict_would_hold_rows'] == (
        values['ordinary_conflict_capacity_evicted_rows'] + values['ordinary_conflict_settled_q1_rejected_rows'])
    assert not values['ordinary_conflict_pending_receipts']
    assert all(isinstance(value, (int, float)) for value in values.values())


def test_cycles_and_final_identity_are_not_silently_reused():
    lanes, parents = frontier()
    audit = policy()
    audit.plan(lanes, parents, cycle=1)
    with pytest.raises(ValueError, match='strictly increase'):
        audit.plan(lanes, parents, cycle=1)
    changed = replace(lanes[0], context=(9,))
    with pytest.raises(RuntimeError, match='identity changed'):
        audit.settle(changed, 2)


def test_no_q2_endpoint_is_noop():
    lanes, parents = frontier()
    audit = OrdinaryConflictParking(32, 8, 7, None)
    assert not audit.plan(lanes, parents, cycle=1).would_hold_branches


@pytest.mark.parametrize('reason', ['no_second', 'agreeing', 'unobserved', 'suspended', 'disabled'])
def test_no_conflict_fastpath_avoids_context_walk_but_retains_cycle_checks(reason, monkeypatch):
    lanes, parents = frontier()
    audit = policy()
    suspended = ()
    if reason == 'no_second': lanes[0].second_token = None
    if reason == 'agreeing': lanes[0].second_token = lanes[0].first_token
    if reason == 'unobserved': lanes[0].stage = 8
    if reason == 'suspended': suspended = (0,)
    if reason == 'disabled': audit.second_stage = None
    def forbidden(*args):
        raise AssertionError('no-conflict cycle must not walk context')
    monkeypatch.setattr(audit, '_ancestry', forbidden)
    assert not audit.plan(lanes, parents, cycle=1, suspended=suspended).would_hold_branches
    assert audit.counts['plans'] == 1 and not audit.active
    with pytest.raises(ValueError, match='strictly increase'):
        audit.plan(lanes, parents, cycle=1)


@pytest.mark.parametrize('kwargs', [dict(mode='off'), dict(hold_mode='forever'), dict(maximum_receipts=0)])
def test_invalid_policy_rejected(kwargs):
    with pytest.raises(ValueError):
        policy(**kwargs)
