from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.ordinary_repair import OrdinaryRepairPolicy
from sglang_recurrent.loopspec.pipeline import (
    PipelineLane, PipelineResult, PipelineSchedule, PrefetchedQ1Node,
    _fill_raven_ordinary_q1_suffix, _restore_ordinary_readout_children, continue_pipelined)
from sglang_recurrent.loopspec.repair_wavefront import RepairWavefront
from test_ordinary_repair import RepairExecutor, parent, leaf


@pytest.fixture(autouse=True)
def raven_family(monkeypatch):
    monkeypatch.setenv('LOOPSPEC_OURO_ORDINARY_CAUSAL_WIDE', '0')


def policy(mode='keep', stages=32, step=8, second=24):
    return OrdinaryRepairPolicy(step_size=step, stages=stages, second_loop=second,
                                max_leaves=4, span=2, continuation=mode)


@pytest.mark.parametrize('mode', ['keep', 'cached'])
def test_q2_is_required_and_invalid_modes_fail(mode):
    with pytest.raises(ValueError, match='requires q2'):
        OrdinaryRepairPolicy(step_size=8, stages=32, continuation=mode)
    with pytest.raises(ValueError, match='off/keep/cached'):
        RepairWavefront('invalid')


def test_pending_final_successor_beats_cold_duplicate_and_is_never_replayed():
    p = policy()
    owner = parent(second_token=7, stage=24)
    head = leaf(stage=16, state=100, first_token=11)
    tail = PipelineLane(24, 4, 11, state=101, branch=3, parent_branch=2,
        context=head.context + (11,), first_token=12, q1_repair_dormant=True)
    p.born(head); p.born(tail)
    p.reuse(owner, 7, [head], kind='q2', cycle=3)
    cold = PipelineLane(0, 4, 11, branch=4, parent_branch=2, context=tail.context)
    rows, ancestry = [head, cold], {1: None, 2: 1, 3: 2, 4: 2}
    ex = NS(schedule=PipelineSchedule(32, 8, 3, live_row_capacity=64),
            _ordinary_repair=p, metrics={'pipeline_cycles': 3})
    next_branch = _restore_ordinary_readout_children(ex, head, rows, ancestry, 5, 20,
                                                    ready_rows=(tail,))
    assert not tail.q1_repair_dormant and tail.stage == 24 and tail.state == 101
    assert tail not in rows  # Already present in pending FINAL, not next DECODE.
    grandchild = next(r for r in rows if r.parent_branch == tail.branch)
    assert grandchild.token == 12 and grandchild.state is None and next_branch == 6
    assert p.wavefront.contains(tail) and p.wavefront.contains(grandchild)
    assert p.wavefront.counts['restore_pending_rows'] == 1
    p.committed(head, 11); p.committed(tail, 12); p.retain([])
    c = p.wavefront.counts
    assert c['q2_roots'] + c['final_roots'] + c['followed_rows'] == (
        c['final_used'] + c['pruned_or_censored'])


def test_saved_readouts_preserve_highest_existing_progress_and_full_context():
    p = policy()
    owner, head = parent(second_token=7), leaf(stage=16, state=100, first_token=11)
    p.born(head); p.reuse(owner, 7, [head], kind='q2', cycle=3)
    warm = PipelineLane(16, 4, 11, state=101, branch=3, parent_branch=2,
                        context=head.context + (11,))
    wrong = PipelineLane(24, 4, 11, state=999, branch=4, parent_branch=2,
                         context=(0, 11))
    cold = PipelineLane(0, 4, 11, branch=5, parent_branch=2, context=warm.context)
    ex = NS(schedule=PipelineSchedule(32, 8, 3, live_row_capacity=64),
            _ordinary_repair=p, metrics={'pipeline_cycles': 3})
    rows = [head, wrong, cold, warm]
    assert _restore_ordinary_readout_children(ex, head, rows, {}, 6, 20) == 6
    assert warm.stage == 16 and warm.state == 101 and p.wavefront.contains(warm)
    assert not p.wavefront.contains(wrong) and not p.wavefront.contains(cold)
    p.wavefront.selected(head, warm, kind='q2')  # No duplicate ownership credit.
    assert p.wavefront.counts['q2_roots'] == 1
    warm.context = (99, 11)
    with pytest.raises(RuntimeError, match='full input changed'):
        p.wavefront.contains(warm)


def cache_fixture(mode='cached', width=4):
    p = policy(mode)
    root = PipelineLane(8, 1, 1, state=1, branch=0, context=(1,), first_token=2)
    nodes = [PrefetchedQ1Node(i, i + 100, i + 1, i + 200) for i in range(2, width + 2)]
    head = PipelineLane(0, 2, 2, state=nodes[0].state, branch=1, parent_branch=0,
        origin_stage=7, context=(1, 2), prefetched_q1=nodes[0],
        prefetched_q1_suffix=tuple(nodes[1:]))
    calls = []
    ex = NS(ordinary_causal_active=True, schedule=PipelineSchedule(32, 8, 3, live_row_capacity=64),
        _ordinary_repair=p, metrics={'pipeline_cycles': 3}, _pending_raven_q1_blocks={},
        q1_tree_reused_rows=0, ordinary_causal_births=0, echo_q1_tree_depth=6,
        materialize_prefetched_q1=lambda lane: calls.append(lane),
        should_prefetch_q1_tree=lambda lane: False)
    p.wavefront.selected(root, head, kind='q2')
    return ex, root, head, calls


def test_cached_suffix_grafts_only_cold_exact_input_and_ignores_other_q2_child():
    ex, root, head, calls = cache_fixture()
    cold = PipelineLane(0, 3, 3, branch=2, parent_branch=1, context=(1, 2, 3))
    other = PipelineLane(16, 3, 99, state=999, branch=3, parent_branch=1, context=(1, 2, 99))
    rows, ancestry = [root, head, other, cold], {0: None, 1: 0, 2: 1, 3: 1}
    _fill_raven_ordinary_q1_suffix(ex, rows, ancestry, 4, 20)
    assert ex.ordinary_causal_births == 4 and ex._ordinary_repair.wavefront.counts['cached_grafts'] == 1
    assert cold.stage == 8 and cold.state == 103 and cold in calls
    assert other.stage == 16 and other.state == 999
    chain = [r for r in rows if ex._ordinary_repair.wavefront.contains(r)]
    assert [r.token for r in chain] == [2, 3, 4, 5, 6]
    assert chain[-1].stage == 0 and chain[-1].state is None


@pytest.mark.parametrize('stage,state,pending', [(8, 888, 0), (0, None, 6), (0, 777, 0)])
def test_cache_never_replaces_advanced_or_pending_tree_row(stage, state, pending):
    ex, root, head, calls = cache_fixture()
    existing = PipelineLane(stage, 3, 3, state=state, branch=2, parent_branch=1,
        context=(1, 2, 3), pending_q1_tree_max_accept=pending)
    rows = [root, head, existing]
    _fill_raven_ordinary_q1_suffix(ex, rows, {0: None, 1: 0, 2: 1}, 3, 20)
    assert ex.ordinary_causal_births == 1 and not calls
    assert existing.stage == stage and existing.state == state
    assert existing.pending_q1_tree_max_accept == pending
    assert ex._ordinary_repair.wavefront.counts['cached_progress_preserved'] == 1


def test_multiple_cached_roots_share_six_row_birth_budget(monkeypatch):
    monkeypatch.setenv('LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS', '6')
    ex, root, head, calls = cache_fixture(width=6)
    alt_nodes = [PrefetchedQ1Node(i, i + 1000, i + 1, i + 2000) for i in range(20, 26)]
    alternate = PipelineLane(0, 2, 20, state=1020, branch=2, parent_branch=0,
        context=(1, 20), prefetched_q1=alt_nodes[0], prefetched_q1_suffix=tuple(alt_nodes[1:]))
    rows = [root, alternate, head]
    _fill_raven_ordinary_q1_suffix(ex, rows, {0: None, 1: 0, 2: 0}, 3, 40)
    assert ex.ordinary_causal_births == 6 and alternate.stage == 0
    assert alternate.prefetched_q1 is alt_nodes[0]
    c = ex._ordinary_repair.wavefront.counts
    assert c['cached_multi_root_batches'] == c['cached_budget_deferrals'] == 1
    assert c['cached_repair_rows'] == 6


@pytest.mark.parametrize('schedule', [(32, 8, 16), (32, 8, 24), (24, 3, 12), (12, 2, 4)])
@pytest.mark.parametrize('mode', ['keep', 'cached'])
@pytest.mark.parametrize('seed', range(4))
@pytest.mark.parametrize('early', ['off', 'spare', 'tails'])
def test_continuation_full_prefix_sensitive_ids_and_roles_close(schedule, mode, seed, early):
    class Executor(RepairExecutor):
        def __init__(self, continuation, early_mode='off'):
            super().__init__(*schedule, span=2, max_leaves=4)
            self._ordinary_repair = OrdinaryRepairPolicy(step_size=schedule[1],
                stages=schedule[0], second_loop=schedule[2], span=2, max_leaves=4,
                continuation=continuation, mode='top2_critical', min_gain=.025,
                early_successors=early_mode)
            self.identities = {}

        def forward(self, lanes):
            self.metrics['pipeline_cycles'] += 1
            self.work_rows += len(lanes) * schedule[1]
            results = []
            for lane in lanes:
                identity = (lane.index, lane.token, lane.context)
                assert self.identities.setdefault(lane.branch, identity) == identity
                assert lane.stage == self.roles.get(lane.branch, 0)
                end = lane.stage + schedule[1] - 1
                self.roles[lane.branch] = end + 1
                h = sum((i + 1) * t for i, t in enumerate(lane.context)) + seed * 101
                target = 1 + h % 127
                first = target if h % 7 else target + 127
                q2 = target if h % 13 else target + 254
                if end == self.schedule.proposal_stage:
                    lane.q1_topk = (first, target if h % 3 else target + 381)
                    results.append(PipelineResult(lane.branch, first, proposed=True))
                elif end == self.schedule.second_stage:
                    results.append(PipelineResult(lane.branch, q2,
                        proposed=q2 != lane.first_token, proposal_action='argmax'))
                elif end == schedule[0] - 1:
                    selected = (self.schedule.proposal_stage if target == lane.first_token else
                        self.schedule.second_stage if target == lane.second_token else None)
                    results.append(PipelineResult(lane.branch, target, accepted_stage=selected))
                else:
                    results.append(PipelineResult(lane.branch, 0))
            return results

    reference, candidate = Executor('off'), Executor(mode, early)
    assert continue_pipelined(1, 56, candidate, initial_context=(90, 91)) == (
        continue_pipelined(1, 56, reference, initial_context=(90, 91)))
    assert candidate.final_ids == reference.final_ids
    c = candidate._ordinary_repair.wavefront.counts
    assert c['q2_roots'] + c['final_roots'] + c['followed_rows'] == (
        c['final_used'] + c['pruned_or_censored'])
    assert not candidate._ordinary_repair.wavefront.rows
    assert not candidate._ordinary_repair.receipts


@pytest.mark.parametrize('schedule', [(32, 8, 16), (32, 8, 24), (24, 3, 12), (12, 2, 4)])
@pytest.mark.parametrize('mode', ['keep', 'cached'])
@pytest.mark.parametrize('birth_budget', ['2', '6', 'full'])
def test_real_cached_suffixes_and_repairs_preserve_every_role(schedule, mode, birth_budget, monkeypatch):
    from test_conflict_pipeline import CachedScriptedExecutor
    monkeypatch.setenv('LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS', birth_budget)

    class Executor(CachedScriptedExecutor):
        def __init__(self, continuation):
            super().__init__(*schedule)
            self._ordinary_repair = OrdinaryRepairPolicy(step_size=schedule[1],
                stages=schedule[0], second_loop=schedule[2], span=2, max_leaves=4,
                continuation=continuation)

        def forward(self, lanes):
            results = super().forward(lanes)
            for lane, result in zip(lanes, results, strict=True):
                if lane.stage + schedule[1] - 1 == self.schedule.proposal_stage:
                    target, _, _ = self.predictions(lane.token, lane.index)
                    lane.q1_topk = (result.prediction, target if target != result.prediction else target + 10)
                    if lane.q1_repair_dormant:
                        lane.prefetched_q1_suffix = ()  # No unmatched repair tree forward.
            return results

        def record_committed_final(self, lane, token):
            super().record_committed_final(lane, token)
            self._ordinary_repair.committed(lane, token)

        def retain_branches(self, rows, accepted_stage=None):
            super().retain_branches(rows, accepted_stage)
            self._ordinary_repair.retain(rows)

    reference, candidate = Executor('off'), Executor(mode)
    assert continue_pipelined(1, 65, candidate, initial_context=(90,)) == (
        continue_pipelined(1, 65, reference, initial_context=(90,))) == list(range(1, 66))
    assert candidate.final_ids == reference.final_ids
    assert candidate.cached_births and not candidate._ordinary_repair.receipts
    c = candidate._ordinary_repair.wavefront.counts
    # Two cache births can make all corrections use existing normal inputs;
    # the larger fixtures must actually select and exercise repair roots.
    if birth_budget != '2':
        assert c['q2_roots'] + c['final_roots'] > 0
    assert c['q2_roots'] + c['final_roots'] + c['followed_rows'] == (
        c['final_used'] + c['pruned_or_censored'])
    assert not candidate._ordinary_repair.wavefront.rows
