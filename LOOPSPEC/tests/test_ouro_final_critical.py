from dataclasses import replace
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.ouro_final_critical import (
    OuroFinalCritical, matching_successors, state_consumer_allowed,
)
from sglang_recurrent.loopspec.pipeline import PipelineLane, PipelineResult, continue_pipelined


def parent():
    return PipelineLane(3, 2, 8, state=1, branch=1, context=(7, 8),
                        first_token=9, second_token=10)


def child(stage=1, **changes):
    values = dict(stage=stage, index=3, token=10, branch=2, state=2,
                  parent_branch=1, origin_stage=1, context=(7, 8, 10))
    return PipelineLane(**(values | changes))


@pytest.mark.parametrize('changes', [dict(token=99), dict(context=(99, 8, 10)),
                                   dict(index=4), dict(parent_branch=99)])
def test_candidate_requires_every_complete_input_field(changes):
    assert matching_successors(parent(), 10, [child(**changes)]) == ()


def test_progress_preserves_default_on_ties_and_uses_only_valid_actual_state():
    policy = OuroFinalCritical(stages=4, step_size=1, mode='progress')
    default = child(stage=1)
    faster = child(stage=2, branch=3, origin_stage=0)
    tied = child(stage=1, branch=4)
    assert policy.choose(parent(), 10, default, [tied], set(), lambda *args: True) is default
    assert policy.choose(parent(), 10, default, [faster], set(), lambda *args: False) is default
    assert policy.choose(parent(), 10, default, [faster], set(), lambda *args: True) is faster
    assert faster.stage == 2 and faster.origin_stage == 0
    assert policy.counts['preserved_steps'] == 1
    assert policy.counts['candidate_role_fallbacks'] == 1


def test_completed_result_wins_only_for_parent_final_selected_token_and_full_prefix():
    policy = OuroFinalCritical(stages=4, step_size=1, mode='progress')
    default = child(stage=2)
    ready = child(stage=3, branch=3, origin_stage=0)
    wrong = child(stage=3, branch=4, token=9, context=(7, 8, 9))
    assert policy.choose(parent(), 10, default, [ready, wrong], {3, 4}, lambda *args: True) is ready
    audit = OuroFinalCritical(stages=4, step_size=1, mode='audit')
    assert audit.choose(parent(), 10, default, [ready], {3}, lambda *args: True) is default


@pytest.mark.parametrize('stages,step,origin', [(4, 1, 1), (16, 2, 7), (32, 8, 15)])
def test_critical_wait_accounting_is_generic_in_pipeline_geometry(stages, step, origin):
    policy = OuroFinalCritical(stages=stages, step_size=step, keep_records=True)
    root = child(stage=step, origin_stage=origin)
    result = PipelineResult(1, 10, accepted_stage=origin)
    policy.selected(parent(), result, root, [root], final_ready=set(), cycle=5)
    policy.committed(root, cycle=5+(stages-step)//step)
    assert policy.counts['q2_selections'] == 1
    assert policy.counts['q2_wait_cycles'] == (stages-step)//step
    assert policy.records[0]['actual_wait'] == policy.records[0]['estimated_wait']
    assert not policy.pending


def test_ledger_is_bounded_full_identity_checked_and_eos_receipts_are_censored():
    policy = OuroFinalCritical(stages=4, step_size=1, keep_records=True, limit=1)
    root = child(stage=0, state=None)
    result = PipelineResult(1, 10, accepted_stage=1)
    policy.selected(parent(), result, root, [root], final_ready=set(), cycle=5)
    with pytest.raises(RuntimeError, match='complete input'):
        policy.committed(replace(root, context=(99, 8, 10)), cycle=6)
    policy.selected(parent(), result, root, [root], final_ready=set(), cycle=6)
    policy.retain([])
    assert len(policy.records) == 1 and not policy.pending
    assert policy.metrics()['ouro_final_critical_censored_roots'] == 1
    with pytest.raises(RuntimeError, match='identity'):
        policy.selected(parent(), result, child(context=(99, 8, 10)), [], final_ready=set(), cycle=7)


@pytest.mark.parametrize('policy', ['final', 'q2_final'])
def test_cache_consumers_do_not_follow_q1_guesses_even_if_token_suffix_matches(policy):
    row = child(origin_stage=0)
    values = dict(policy=policy, committed_index=2, committed_context=(7, 8), second_stage=1)
    assert not state_consumer_allowed(row, **values)
    assert state_consumer_allowed(row, **(values | dict(committed_index=3, committed_context=row.context)))
    assert not state_consumer_allowed(row, **(values | dict(committed_index=3, committed_context=(99, 8, 10))))
    assert state_consumer_allowed(child(origin_stage=1), **values) == (policy == 'q2_final')
    assert state_consumer_allowed(row, **(values | dict(policy='all')))


@pytest.mark.parametrize('fault', ['state', 'pending_tree', 'stale_parent', 'missing', 'length', 'pending_kv'])
def test_runtime_progress_selection_checks_all_completed_core_roles(fault):
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    row = child(stage=2)
    node = NS(core_cursors={s:NS(seq_len=7, pending_parent_req_pool_idx=None) for s in range(2)})
    ex = NS(schedule=NS(step_size=1, stages=4), _branch_parents={2:1},
            request=NS(prefill_len=3, branch_manager=NS(_branch_nodes={2:node})))
    if fault == 'state': row.state = None
    if fault == 'pending_tree': row.pending_q1_tree_max_accept = 6
    if fault == 'stale_parent': ex._branch_parents[2] = 99
    if fault == 'missing': del node.core_cursors[1]
    if fault == 'length': node.core_cursors[1].seq_len = 6
    if fault == 'pending_kv': node.core_cursors[1].pending_parent_req_pool_idx = 0
    assert not LosslessLoopSpecExecutor._valid_ouro_final_successor(ex, row, parent(), False)


def test_reuse_scope_gate_runs_before_gpu_state_or_role_mutation():
    from collections import Counter
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    ex = NS(_q1_state_reuse=NS(counts=Counter()), _q1_state_consumers='final',
        _tree_committed_length=2, _tree_committed_context=(7, 8), schedule=NS(second_stage=1))
    assert LosslessLoopSpecExecutor._reuse_completed_q1(ex, child()) is None
    assert ex._q1_state_reuse.counts['consumer_scope_skips'] == 1


@pytest.mark.parametrize('schedule', [(4, 1, 2), (16, 2, 8), (32, 8, 16)])
@pytest.mark.parametrize('mode', ['audit', 'progress'])
def test_pipeline_keeps_parent_final_authority_and_every_core_iteration(schedule, mode):
    from test_conflict_pipeline import CachedScriptedExecutor
    class Executor(CachedScriptedExecutor):
        def __init__(self):
            super().__init__(*schedule)
            self._ouro_final_critical = OuroFinalCritical(stages=schedule[0],
                step_size=schedule[1], mode=mode, keep_records=True)

        def select_critical_final_successor(self, parent, result, default, rows, ready):
            return self._ouro_final_critical.choose(parent, result.prediction, default, rows,
                ready, lambda row, owner, final_ready: self.roles.get(row.branch, 0) >= row.stage)

        def record_critical_final_successor(self, parent, result, selected, rows, ready):
            self._ouro_final_critical.selected(parent, result, selected, rows,
                final_ready=ready, cycle=self.metrics['pipeline_cycles'])

        def record_committed_final(self, lane, token):
            super().record_committed_final(lane, token)
            self._ouro_final_critical.committed(lane, cycle=self.metrics['pipeline_cycles'])

        def retain_branches(self, lanes, accepted_stage=None):
            super().retain_branches(lanes, accepted_stage)
            self._ouro_final_critical.retain(lanes)

    reference, actual = CachedScriptedExecutor(*schedule), Executor()
    assert continue_pipelined(1, 65, actual, initial_context=(90,)) == continue_pipelined(1, 65, reference, initial_context=(90,))
    assert actual.final_ids == reference.final_ids == list(range(2, 66))
    assert not actual._ouro_final_critical.pending
    assert actual._ouro_final_critical.counts['selections'] > 0
    if mode == 'audit':
        assert actual.roles == reference.roles and actual.metrics == reference.metrics


@pytest.mark.parametrize('model', ['Ouro-1.4B-Thinking', 'Ouro-2.6B-Thinking'])
def test_benchmark_matches_operators_preserves_graphs_and_all_four_loops(model):
    sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
    bench = importlib.import_module('benchmark_ouro_final_critical')
    rows = bench.specs(bench.run_family.__globals__['REPO'] / 'models' / model)
    by_name = {r['name']:r for r in rows}
    for row in rows:
        assert row['K'] == 1 and row['second'] == 2
        assert row['env']['LOOPSPEC_OURO_NORM_FUSION'] == 'both'
        if row['arm'] == 'fusion':
            assert (row['nodes'], row['depth'], row['gate'], row['reserve']) == (8, 6, 2, 2)
            assert row['env']['LOOPSPEC_OURO_JOINT_Q1_CORE'] == 'joined'
            assert row['env']['LOOPSPEC_OURO_JOINT_Q1_INLINE_POST'] == '1'
            assert row['env']['LOOPSPEC_Q1_TREE_BONUS_PROBE'] == '0'
    assert by_name['fusion_final_reuse']['env']['LOOPSPEC_OURO_Q1_STATE_CONSUMERS'] == 'final'
    assert by_name['fusion_q2_final_reuse']['env']['LOOPSPEC_OURO_Q1_STATE_SCOPE'] == 'tree_heads'
    assert by_name['fusion_final_store']['env']['LOOPSPEC_OURO_Q1_STATE_REUSE'] == 'store'
    assert by_name['fusion_conflict_shadow']['env']['LOOPSPEC_OURO_CONFLICT_PARK'] == 'shadow'


def test_generation_log_preserves_final_critical_counters_and_bounded_records():
    import json
    from sglang_recurrent.server.metrics import log_decode_metrics
    captured = []
    logger = NS(info=lambda pattern, payload: captured.append(json.loads(payload)))
    stats = dict.fromkeys(('pipeline_cycles', 'pre_rows', 'recurrent_rows', 'post_rows',
        'verified_proposals', 'first_rejections', 'second_verifications',
        'second_acceptances', 'second_rejections'), 0)
    stats.update(ouro_final_critical_wait_cycles=7,
        ouro_final_critical_histogram={'selected_stage_1':2},
        ouro_final_critical_records=[{'selected_stage':1, 'actual_wait':3}])
    log_decode_metrics(logger, 10, 1., stats)
    assert captured[0]['ouro_final_critical_wait_cycles'] == 7
    assert captured[0]['ouro_final_critical_histogram'] == stats['ouro_final_critical_histogram']
    assert captured[0]['ouro_final_critical_records'] == stats['ouro_final_critical_records']


def test_conflict_birth_gate_preserves_direct_repair_head_and_holds_only_its_wrong_grandchild():
    from sglang_recurrent.loopspec.ordinary_conflict import OrdinaryConflictParking
    root = parent()
    root.stage, root.index, root.token, root.context = 2, 1, 7, (7,)
    old_head = PipelineLane(1, 2, 9, state=2, branch=2, parent_branch=1,
        origin_stage=0, context=(7, 9), first_token=11)
    q2_head = PipelineLane(0, 2, 10, branch=3, parent_branch=1,
        origin_stage=1, context=(7, 10))
    wrong_tree = PipelineLane(0, 3, 11, branch=4, parent_branch=2,
        origin_stage=0, context=(7, 9, 11), pending_q1_tree_max_accept=6)
    rows, parents = [root, old_head, q2_head, wrong_tree], {1:None, 2:1, 3:1, 4:2}
    old = OrdinaryConflictParking(4, 1, 0, 1, mode='park_deep', hold_mode='until_final')
    new = OrdinaryConflictParking(4, 1, 0, 1, mode='park_deep', hold_mode='until_final', include_births=True)
    assert not old.plan(rows, parents, cycle=1).held_branches
    assert new.plan(rows, parents, cycle=1).held_branches == {4}
    assert wrong_tree.pending_q1_tree_max_accept == 6 and wrong_tree.state is None
    new.settle(root, 9)  # q2 was wrong; FINAL retains the old head and tree.
    assert new.counts['settled_actual_q1_selected_rows'] == 1
    root.stage = 4
    assert not new.plan(rows, parents, cycle=2).held_branches
    assert new.counts['held_pending_tree_roots'] == 1


@pytest.mark.parametrize('schedule', [(4, 1, 2), (16, 2, 8), (32, 8, 16)])
def test_birth_parking_keeps_final_outputs_and_cached_wavefront_progress(schedule):
    from sglang_recurrent.loopspec.ordinary_conflict import OrdinaryConflictParking
    from test_conflict_pipeline import CachedScriptedExecutor
    reference = CachedScriptedExecutor(*schedule)
    actual = CachedScriptedExecutor(*schedule)
    actual._ordinary_conflict = OrdinaryConflictParking(schedule[0], schedule[1],
        actual.schedule.proposal_stage, actual.schedule.second_stage,
        mode='park_deep', hold_mode='until_final', include_births=True)
    assert continue_pipelined(1, 65, actual, initial_context=(90,)) == continue_pipelined(1, 65, reference, initial_context=(90,))
    assert actual.final_ids == reference.final_ids == list(range(2, 66))
    assert not actual._ordinary_conflict.active
    assert actual._ordinary_conflict.counts['invalid_identity_rows'] == 0
    assert actual._ordinary_conflict.counts['held_rows'] > 0
