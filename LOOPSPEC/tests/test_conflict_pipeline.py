"""Parking never changes a token's actual final authorization or core roles."""
import pytest

from sglang_recurrent.loopspec.pipeline import PipelineResult, PipelineSchedule, PrefetchedQ1Node, continue_pipelined
from sglang_recurrent.loopspec.ordinary_conflict import OrdinaryConflictParking


class ScriptedExecutor:
    ordinary_causal_active = True
    _pending_raven_q1_blocks = {}

    def __init__(self, stages, stride, second, mode='off', hold='early'):
        self.schedule = PipelineSchedule(stages, stride, second // stride)
        self.metrics = {'pipeline_cycles': 0}
        self._ordinary_conflict = None if mode == 'off' else OrdinaryConflictParking(
            stages=stages, step_size=stride, proposal_stage=self.schedule.proposal_stage,
            second_stage=self.schedule.second_stage, mode=mode, hold_mode=hold)
        self.roles = {}
        self.final_ids = []

    def should_stop(self, output_ids):
        return False

    @staticmethod
    def predictions(token, index):
        target = token + 1
        first = target + (10 if index % 5 == 3 else 0)
        second = target + (20 if index % 7 == 5 else 0)
        return target, first, second

    def forward(self, lanes):
        self.metrics['pipeline_cycles'] += 1
        assert self.metrics['pipeline_cycles'] < 500
        results = []
        for lane in lanes:
            assert lane.stage == self.roles.get(lane.branch, 0)
            self.roles[lane.branch] = lane.stage + self.schedule.step_size
            end = self.roles[lane.branch] - 1
            target, first, second = self.predictions(lane.token, lane.index)
            if end == self.schedule.proposal_stage:
                result = PipelineResult(lane.branch, first, proposed=True)
            elif end == self.schedule.second_stage:
                result = PipelineResult(lane.branch, second,
                    proposed=second != lane.first_token, proposal_action='argmax')
            elif end == self.schedule.stages - 1:
                selected = (self.schedule.proposal_stage if target == lane.first_token else
                            self.schedule.second_stage if target == lane.second_token else None)
                result = PipelineResult(lane.branch, target, accepted_stage=selected)
            else:
                result = PipelineResult(lane.branch, -1)
            results.append(result)
        return results

    def record_committed_final(self, lane, token):
        assert self.roles[lane.branch] == self.schedule.stages
        self.final_ids.append(token)
        if self._ordinary_conflict is not None:
            self._ordinary_conflict.settle(lane, token, cycle=self.metrics['pipeline_cycles'])

    def retain_branches(self, lanes, accepted_stage=None):
        if self._ordinary_conflict is not None:
            self._ordinary_conflict.retain(lanes)
            if not lanes:
                self._ordinary_conflict.close()


@pytest.mark.parametrize('schedule', [(32, 8, 16), (12, 2, 4), (16, 2, 8)])
@pytest.mark.parametrize('mode,hold', [('shadow', 'early'), ('park_deep', 'early'),
                                     ('park_deep', 'until_final')])
def test_parking_preserves_final_ids_and_no_core_role_repetition(schedule, mode, hold):
    reference = ScriptedExecutor(*schedule)
    modified = ScriptedExecutor(*schedule, mode=mode, hold=hold)
    expected = continue_pipelined(1, 35, reference, initial_context=(90,))
    actual = continue_pipelined(1, 35, modified, initial_context=(90,))
    assert actual == expected == list(range(1, 36))
    assert modified.final_ids == reference.final_ids
    if mode == 'shadow':
        assert modified.metrics == reference.metrics
        assert modified.roles == reference.roles


class CachedScriptedExecutor(ScriptedExecutor):
    """Faithful q1 cache births, while every uncached core role is tracked."""
    echo_q1_tree = True
    echo_q1_tree_depth = 6
    q1_tree_reused_rows = 0
    ordinary_causal_births = 0

    @staticmethod
    def predictions(token, index):
        target, first, second = ScriptedExecutor.predictions(token, index)
        # The initial canonical root provides a guaranteed q2-error/final-q1
        # reversal with a deep cached suffix, before any ancestor can prune it.
        return target, first, target + 20 if index == 1 else second

    def __init__(self, stages, stride, second, mode='off', hold='early'):
        super().__init__(stages, stride, second, mode, hold)
        self.schedule = PipelineSchedule(stages, stride, second // stride, live_row_capacity=64)
        self.cached_serial = 1000
        self.cached_births = set()
        self.actual_core_rows = 0

    def should_prefetch_q1_tree(self, lane):
        return False  # Test installs exact deterministic q1 results below.

    def materialize_prefetched_q1(self, lane):
        assert lane.stage == 0 and lane.prefetched_q1 is not None
        assert lane.branch not in self.roles
        self.roles[lane.branch] = self.schedule.step_size
        self.cached_births.add(lane.branch)

    def forward(self, lanes):
        cached = {lane.branch: lane.prefetched_q1 for lane in lanes
                  if lane.stage == 0 and lane.prefetched_q1 is not None}
        work = [lane for lane in lanes if lane.branch not in cached]
        self.actual_core_rows += len(work) * self.schedule.step_size
        computed = dict(zip((lane.branch for lane in work), super().forward(work), strict=True))
        results = []
        for lane in lanes:
            if lane.branch in cached:
                assert self.roles[lane.branch] == self.schedule.step_size
                result = PipelineResult(lane.state, cached[lane.branch].prediction, proposed=True)
                lane.prefetched_q1 = None
                self.q1_tree_reused_rows += 1
            else:
                result = computed[lane.branch]
            results.append(result)
        for lane, result in zip(lanes, results, strict=True):
            if (lane.branch in cached
                    or lane.stage + self.schedule.step_size - 1 != self.schedule.proposal_stage):
                continue
            token = result.prediction
            nodes = []
            for offset in range(1, self.echo_q1_tree_depth + 1):
                _, prediction, _ = self.predictions(token, lane.index + offset)
                self.cached_serial += 1
                nodes.append(PrefetchedQ1Node(token, self.cached_serial, prediction, self.cached_serial))
                token = prediction
            lane.prefetched_q1_suffix = tuple(nodes)
        return results


@pytest.mark.parametrize('schedule', [(32, 8, 16), (12, 2, 4), (16, 2, 8)])
@pytest.mark.parametrize('mode,hold', [('shadow', 'early'), ('park_deep', 'early'),
                                     ('park_deep', 'until_final')])
def test_cached_wide_wavefront_really_parks_and_resumes_on_final_q1_reversals(schedule, mode, hold, monkeypatch):
    monkeypatch.setenv('LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS', 'full')
    reference = CachedScriptedExecutor(*schedule)
    modified = CachedScriptedExecutor(*schedule, mode=mode, hold=hold)
    expected = continue_pipelined(1, 65, reference, initial_context=(90,))
    actual = continue_pipelined(1, 65, modified, initial_context=(90,))
    assert actual == expected == list(range(1, 66))
    assert modified.final_ids == reference.final_ids
    assert modified.cached_births
    counts = modified._ordinary_conflict.counts
    assert counts['invalid_identity_rows'] == 0  # Including roots after final pruning.
    assert counts['candidate_rows'] > 0
    assert counts['settled_q1_rejected_rows'] > 0
    assert counts['settled_q1_selected_rows'] > 0  # q2 wrong, final returns to q1.
    assert not modified._ordinary_conflict.active
    assert counts['would_hold_rows'] == sum(counts[key] for key in (
        'settled_q1_selected_rows', 'settled_q1_rejected_rows',
        'settled_ancestor_pruned_rows', 'censored_rows', 'capacity_evicted_rows'))
    if mode == 'shadow':
        assert counts['held_rows'] == 0
        assert modified.metrics == reference.metrics
        assert modified.roles == reference.roles
        assert modified.actual_core_rows == reference.actual_core_rows
    else:
        assert counts['held_rows'] > 0
