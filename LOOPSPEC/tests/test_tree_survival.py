from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.tree_survival import (
    ancestor_evidence, capture_tree_widths, root_candidate_score, TreeSurvivalLedger)


def lane(branch, context, parent=None, stage=0, first=None, second=None):
    return NS(branch=branch, context=tuple(context), token=context[-1],
              index=len(context), parent_branch=parent, stage=stage,
              first_token=first, second_token=second)


def test_q2_endpoint_must_have_finished_and_uses_actual_alternative():
    root = lane(3, [10, 11, 12], 2)
    parent = lane(2, [10, 11], 1, stage=16, first=12, second=20)
    ancestor = lane(1, [10], stage=24, first=11)
    rows = {1: ancestor, 2: parent}
    assert ancestor_evidence(root, rows, 15) == dict(agreeing=1, conflicting=1, unknown=0)
    parent.stage = 15
    assert ancestor_evidence(root, rows, 15) == dict(agreeing=1, conflicting=0, unknown=1)
    parent.stage, parent.second_token = 16, None
    assert ancestor_evidence(root, rows, 15) == dict(agreeing=2, conflicting=0, unknown=0)
    assert ancestor_evidence(root, rows, None) == dict(agreeing=0, conflicting=0, unknown=2)


def test_missing_ancestors_are_unknown_not_rejection_and_full_context_required():
    root = lane(3, [10, 11, 12], 2)
    assert ancestor_evidence(root, {}, 15) == dict(agreeing=0, conflicting=0, unknown=0)
    parent = lane(2, [99, 11], first=12, stage=32)
    with pytest.raises(RuntimeError, match='context mismatch'):
        ancestor_evidence(root, {2: parent}, 15)


def test_root_rejection_is_not_local_tree_acceptance():
    ledger = TreeSurvivalLedger(True)
    ledger.add(lane(2, [10, 11], 1), (11, 12, 13), 16, {})
    ledger.committed(lane(1, [10]), 20)
    assert ledger.counts['ancestor_lost'] == 1
    assert ledger.counts['final_nodes'] == ledger.counts['root_selected'] == 0
    assert ledger.records[0]['outcome'] == 'ancestor_lost'


def test_partial_suffix_rejection_still_counts_root_final_and_actual_cache_use():
    ledger = TreeSurvivalLedger(True)
    root = lane(2, [10, 11], 1)
    ledger.add(root, (11, 12, 13), 16, {})
    ledger.cache_used(root)
    ledger.cache_used(root)  # Exactly once, even if multiple callbacks see it.
    ledger.committed(lane(1, [10]), 11)
    ledger.committed(root, 20)
    assert ledger.counts['root_selected'] == ledger.counts['suffix_lost'] == 1
    assert ledger.counts['final_nodes'] == ledger.counts['final_cache_used_nodes'] == 1
    assert ledger.counts['cache_used_nodes'] == 1


def test_complete_requires_last_input_final_not_just_last_token_selection():
    ledger = TreeSurvivalLedger(True)
    root = lane(2, [10, 11], 1)
    ledger.add(root, (11, 12), 8, {})
    ledger.committed(lane(1, [10]), 11)
    ledger.cache_used(root)
    ledger.committed(root, 12)
    assert ledger.counts['complete'] == 0
    tail = lane(3, [10, 11, 12], 2)
    ledger.cache_used(tail)
    ledger.committed(tail, 999)  # Bonus is unconstrained by the accepted path.
    assert ledger.counts['complete'] == 1
    assert ledger.counts['final_nodes'] == ledger.counts['final_cache_used_nodes'] == 2


def test_eos_is_censoring_not_ancestor_rejection_and_same_token_wrong_prefix_not_used():
    ledger = TreeSurvivalLedger(True)
    root = lane(2, [10, 11], 1)
    ledger.add(root, (11, 12), 8, {})
    ledger.cache_used(lane(9, [99, 11]))
    assert ledger.counts['cache_used_nodes'] == 0
    ledger.committed(lane(1, [10]), 11)
    ledger.close()
    ledger.close()
    assert ledger.counts['censored'] == ledger.counts['root_selected'] == 1
    assert ledger.counts['ancestor_lost'] == 0


@pytest.mark.parametrize('stages,K', [(4, 1), (32, 4), (24, 3), (64, 8)])
def test_stage_policy_is_not_hardcoded_to_raven_loop_count(stages, K):
    q2 = stages // 2 - 1
    parent = lane(1, [10], stage=q2 + 1, first=12, second=11)
    assert ancestor_evidence(lane(2, [10, 11], 1), {1: parent}, q2)['agreeing'] == 1


def test_capture_buckets_cover_budget_without_changing_tree_budget():
    assert capture_tree_widths(16, '16,4,8,8') == [4, 8, 16]
    assert capture_tree_widths(16, '') == [16]
    assert capture_tree_widths(16, '', True) == [8, 16]
    for invalid in ('4,8', '0,16', '-1,16', '4,32'):
        with pytest.raises(ValueError):
            capture_tree_widths(16, invalid)


def root_lane(branch, context, parent, origin, stage=0):
    row = lane(branch, context, parent, stage=stage)
    row.origin_stage = origin
    row.state, row.prefetched_q1, row.pending_q1_tree_max_accept = None, None, 0
    return row


def score(root, rows, policy='reliable', C=1, context=(10,)):
    return root_candidate_score(root, rows, second_stage=15, proposal_stage=3,
        final_stage=31, committed_length=C, committed_context=context, policy=policy)


def test_already_final_selected_root_is_not_rejected_by_old_q2():
    parent = lane(1, [10], stage=32, first=12, second=20)
    root = root_lane(2, [10, 11], 1, 31)
    candidate, evidence = score(root, {1: parent}, C=2, context=(10, 11))
    assert not candidate[0] and evidence == dict(agreeing=0, conflicting=0, unknown=0, committed_edges=1)
    assert ancestor_evidence(root, {1: parent}, 15)['conflicting'] == 1


def test_committed_block_can_collapse_physical_ancestry_but_speculative_edge_cannot():
    parent = lane(1, [10], stage=32, first=20)
    root = root_lane(2, [10, 11, 12, 13], 1, 31)
    assert score(root, {1: parent}, C=4, context=(10, 11, 12, 13))[1]['committed_edges'] == 1
    assert score(root, {1: parent}, C=4, context=(10, 11, 99, 13)) is None
    with pytest.raises(RuntimeError, match='context mismatch'):
        ancestor_evidence(root, {1: parent}, 15, committed_length=3)


def test_q1_only_policy_never_relabels_q2_as_q1_verification():
    parent = lane(1, [10], stage=16, first=12, second=11)
    q2root = root_lane(2, [10, 11], 1, 15)
    assert score(q2root, {1: parent}, policy='q1_frontier') is None
    assert score(q2root, {1: parent}, policy='q2_frontier')[1]['agreeing'] == 1
    assert score(q2root, {1: parent}, policy='reliable') is not None
    q1root = root_lane(3, [10, 12], 1, 3)
    assert score(q1root, {1: parent}, policy='q1_frontier')[1]['conflicting'] == 1


def test_unresolved_private_bonus_ancestor_blocks_nested_tree_not_wavefront():
    parent = lane(1, [10], stage=2, first=11)
    bonus = lane(2, [10, 11, 12, 13], 1, stage=1, first=14)
    bonus.q1_block_bonus_candidate = True
    root = root_lane(3, [10, 11, 12, 13, 14], 2, 3)
    rows = {1: parent, 2: bonus}
    evidence = ancestor_evidence(root, rows, 15, committed_length=1)
    assert evidence['pending_block_edges'] == 1 and not evidence['conflicting']
    assert score(root, rows, C=1, context=(10,)) is None
    assert bonus.stage == 1 and bonus.first_token == 14 and root.stage == 0
    # Once final has settled the block, the same bonus descendant is eligible.
    assert score(root, rows, C=4, context=(10, 11, 12, 13))[1]['committed_edges'] == 1


def test_bonus_marker_does_not_allow_inconsistent_prefix_or_index():
    parent = lane(1, [10], stage=2, first=11)
    bonus = lane(2, [99, 11, 12, 13], 1, stage=1, first=14)
    bonus.q1_block_bonus_candidate = True
    with pytest.raises(RuntimeError, match='context mismatch'):
        ancestor_evidence(bonus, {1: parent}, 15, committed_length=1)
    bonus.context, bonus.index = (10, 11, 12, 13), 5
    with pytest.raises(RuntimeError, match='context mismatch'):
        ancestor_evidence(bonus, {1: parent}, 15, committed_length=1)


def test_rank_confirmed_root_ahead_of_future_q1_and_never_rewind_state():
    parent = lane(1, [10], stage=32, first=11)
    root = root_lane(2, [10, 11], 1, 3)
    future = root_lane(3, [10, 11, 12], 2, 3)
    rows = {1: parent, 2: root}
    assert score(root, rows, C=2, context=(10, 11))[0] < score(future, rows, C=2, context=(10, 11))[0]
    assert score(root, rows, C=2, context=(10, 99)) is None
    assert score(future, rows, policy='committed', C=2, context=(10, 11)) is None
    for attribute, value in (('state', 8), ('stage', 4), ('pending_q1_tree_max_accept', 6)):
        row = root_lane(2, [10, 11], 1, 3)
        setattr(row, attribute, value)
        assert score(row, rows) is None


def test_q1_prediction_final_agreement_and_bonus_are_conditioned_on_valid_input():
    ledger = TreeSurvivalLedger(True)
    root = lane(2, [10, 11], 1)
    ledger.add(root, (11, 12), 8, {}, next_token=13)
    ledger.committed(lane(1, [10]), 11)
    ledger.committed(root, 12)
    ledger.committed(lane(3, [10, 11, 12], 2), 99)
    assert ledger.counts['final_predictions_compared'] == 2
    assert ledger.counts['final_predictions_matched'] == 1
    assert ledger.counts['bonus_predictions_compared'] == 1
    assert ledger.counts['bonus_predictions_matched'] == 0
    assert ledger.counts['complete'] == 1  # Input path survived; bonus can reject.
    rejected = TreeSurvivalLedger()
    rejected.add(root, (11, 12), 8, {}, next_token=13)
    rejected.committed(lane(1, [10]), 20)
    assert rejected.counts['final_predictions_compared'] == 0


def test_deferred_selector_only_marks_one_surviving_uncomputed_root_and_keeps_progress():
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    from sglang_recurrent.loopspec.pipeline import PipelineLane, PipelineSchedule
    ex = NS(_tree_root_policy='reliable', echo_q1_tree=True, _tree_known_lanes={},
        schedule=PipelineSchedule(32, 4, 4, live_row_capacity=64), max_new_tokens=30,
        echo_q1_tree_depth=6, echo_q1_block_bonus_tree_cache=False,
        _tree_root_counts=dict(candidates=0, no_eligible=0, failed_admission=0, selected=0),
        _tree_selecting_root=False, should_prefetch_q1_tree=lambda _: True)
    final = PipelineLane(32, 1, 10, state=7, branch=1, context=(10,), first_token=12, second_token=20)
    head = PipelineLane(0, 2, 11, branch=2, parent_branch=1, origin_stage=31, context=(10, 11))
    ready = PipelineLane(16, 3, 12, state=8, branch=3, parent_branch=2, origin_stage=3, context=(10, 11, 12))
    ex._tree_known_lanes[1] = final
    chosen = LosslessLoopSpecExecutor.select_next_q1_tree_root(ex, (head, ready), 2, (10, 11))
    assert chosen is head and head.pending_q1_tree_max_accept == 6
    assert ready.stage == 16 and ready.state == 8 and not ready.pending_q1_tree_max_accept
    assert not ex._tree_selecting_root and ex._tree_root_counts['selected'] == 1
    assert LosslessLoopSpecExecutor.select_next_q1_tree_root(ex, (head, ready), 2, (10, 11)) is None


def test_pipeline_root_selection_runs_after_final_pruning():
    from sglang_recurrent.loopspec.pipeline import PipelineSchedule, PipelineResult, continue_pipelined
    class Executor:
        schedule = PipelineSchedule(8, 2, 2)
        def __init__(self):
            self.selections = 0
        def should_stop(self, ids):
            return False
        def retain_branches(self, lanes, accepted_stage=None):
            pass
        def forward(self, lanes):
            rows = []
            for lane in lanes:
                end = lane.stage + 1
                if end == 1:
                    rows.append(PipelineResult(lane.branch, lane.token + 100, proposed=True))
                elif end == 3:
                    rows.append(PipelineResult(lane.branch, lane.token + 1, proposed=True, proposal_action='argmax'))
                else:
                    rows.append(PipelineResult(lane.branch, lane.token + 1,
                        accepted_stage=3 if end == 7 else None))
            return rows
        def select_next_q1_tree_root(self, lanes, C, context):
            self.selections += 1
            for row in lanes:
                known = min(len(row.context), len(context))
                assert row.context[:known] == context[:known]
                assert row.index >= C
    ex = Executor()
    assert continue_pipelined(1, 12, ex, initial_context=(90,)) == list(range(1, 13))
    assert ex.selections > 0
