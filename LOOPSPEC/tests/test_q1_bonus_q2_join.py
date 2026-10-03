from collections import Counter
from types import SimpleNamespace as NS
import pytest

from sglang_recurrent.loopspec.pipeline import PipelineLane, PrefetchedQ1Node, _fill_raven_ordinary_q1_suffix
from sglang_recurrent.loopspec.pipeline import PipelineSchedule, PipelineResult, continue_pipelined
from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
from sglang_recurrent.loopspec.q1_bonus_task import DeferredQ1Bonus, bonus_q2_join_eligible
from sglang_recurrent.loopspec.ordinary_causal import causal_stage_ready


def rows(K=8):
    parent = PipelineLane(K, 1, 10, state=1, branch=1, context=(1, 10), first_token=11)
    lane = PipelineLane(0, 2, 11, branch=2, parent_branch=1, origin_stage=K-1, context=(1, 10, 11))
    return parent, lane, {1: None, 2: 1}, NS(proposal_stage=K-1, max_rows=64)


@pytest.mark.parametrize('K', [1, 2, 4, 8, 16])
def test_join_requires_real_equal_stage_causal_prefix(K):
    parent, lane, parents, schedule = rows(K)
    assert bonus_q2_join_eligible(lane, [parent, lane], parents, schedule, 4)
    assert lane.stage == 0 and lane.state is None  # Planner is read-only.
    parent.stage = K-1
    assert not bonus_q2_join_eligible(lane, [parent, lane], parents, schedule, 4)
    parent.stage = K
    parent.first_token = 999
    assert not bonus_q2_join_eligible(lane, [parent, lane], parents, schedule, 4)
    parent.first_token = 11
    lane.context = (9, 10, 11)
    assert not bonus_q2_join_eligible(lane, [parent, lane], parents, schedule, 4)


def test_join_respects_capacity_and_other_cached_roots():
    parent, lane, parents, schedule = rows()
    schedule.max_rows = 6
    assert not bonus_q2_join_eligible(lane, [parent, lane], parents, schedule, 4)
    schedule.max_rows = 64
    other = PipelineLane(0, 3, 20, branch=5, prefetched_q1=object())
    assert not bonus_q2_join_eligible(lane, [parent, lane, other], parents, schedule, 4)


class Event:
    def __init__(self, ready, log):
        self.ready, self.log = ready, log
    def query(self):
        self.log.append('query')
        return self.ready
    def elapsed_time(self, other):
        return 1.


@pytest.mark.parametrize('policy,ready,joined', [('ready', False, False), ('ready', True, True), ('wait', False, True)])
def test_join_publishes_before_planning_without_launching_q2(policy, ready, joined, monkeypatch):
    monkeypatch.setenv('LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS', 'full')
    parent, lane, parents, schedule = rows()
    log = []
    event = Event(ready, log)
    pending = NS(done=event, started=event, model_done=event, max_accept=2,
                 phase_events=None, tree=object(), host_wait_seconds=0.)
    task = DeferredQ1Bonus(parent, pending, 2, lane.context, 4)
    ex = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
    ex._q1_tree_bonus_join_q2, ex._deferred_q1_bonus = policy, task
    ex._q1_tree_coverage, ex._branch_parents = Counter(), parents
    ex.schedule, ex.metrics = schedule, dict(pipeline_cycles=5)
    ex._bonus_q2_join_branches = set()
    ex._tree_survival = None
    ex.echo_q1_tree_block_ready_gate = False
    ex._q1_tree_yield_gate = NS(observe=lambda *args: None)
    ex.q1_tree_gpu_seconds = ex.q1_tree_gpu_model_seconds = ex.q1_tree_gpu_select_seconds = 0.
    cached = (PrefetchedQ1Node(11, 11, 12, 111), PrefetchedQ1Node(12, 12, 13, 112))
    def finish(launched):
        log.append('finish-q1')
        assert pending.deferred_bonus_consumer and pending.bonus_prepared
        return cached
    ex.finish_prefetch_q1_tree = finish
    ex.materialize_prefetched_q1 = lambda lane: log.append(('kv', lane.token))
    ex.extend_q1_tree_overlay = lambda *args: None
    ex._record_deferred_bonus_cost = lambda *args: None
    live = [parent, lane]
    assert ex.join_ready_q1_bonus(live, parents) == joined
    if not joined:
        assert log == ['query'] and ex._deferred_q1_bonus is task
        assert lane.state is None and lane.pending_q1_tree_max_accept == 0
        return
    assert ex._deferred_q1_bonus is None
    assert ex._q1_tree_coverage['bonus_q2_join_aligned_calls'] == 1
    assert ex._q1_tree_coverage['bonus_deferred_age_cycles'] == 1
    # Promotion and child births use the existing CPU planner, no forward.
    ex.ordinary_causal_active = True
    ex.q1_tree_reused_rows = ex.ordinary_causal_births = 0
    ex.should_prefetch_q1_tree = lambda lane: False
    _fill_raven_ordinary_q1_suffix(ex, live, parents, 3, 64)
    assert [row.stage for row in live] == [8, 8, 8, 0]
    assert [row.token for row in live] == [10, 11, 12, 13]
    assert all(causal_stage_ready(row, {x.branch: x for x in live}, parents, 7) for row in live)
    assert lane.first_token == 12 and live[2].first_token == 13
    assert log.count('finish-q1') == 1
    assert ex._q1_tree_coverage['bonus_q2_join_inputs'] == 2


@pytest.mark.parametrize('S,K,second', [(8,1,4),(16,2,4),(32,8,2),(64,16,2)])
@pytest.mark.parametrize('reject', [False, True])
def test_cycle_hook_advances_bonus_and_parent_in_one_normal_batch(S,K,second,reject):
    class Executor:
        schedule = PipelineSchedule(S,K,second)
        ordinary_causal_active = True
        ordinary_causal_births = q1_tree_reused_rows = 0
        _pending_raven_q1_blocks = {}
        def __init__(self):
            self.joined = False
            self.batches = []
        def should_stop(self, token): return False
        def retain_branches(self, *args): pass
        def should_prefetch_q1_tree(self, lane): return False
        def materialize_prefetched_q1(self, lane): pass
        def join_ready_q1_bonus(self, lanes, parents):
            if self.joined: return False
            lane = next((row for row in lanes if row.index == 2 and row.stage == 0), None)
            if lane is None: return False
            self.joined = True
            lane.state = 2
            lane.prefetched_q1 = PrefetchedQ1Node(2, 2, 3, 22)
            lane.prefetched_q1_suffix = (PrefetchedQ1Node(3, 3, 4, 23),)
            return True
        def forward(self, lanes):
            self.batches.append([(row.index,row.stage) for row in lanes])
            results = []
            for row in lanes:
                end = row.stage+K-1
                prediction = 99 if reject and end == S-1 and row.index == 4 else row.token+1
                results.append(PipelineResult(row.state if row.state is not None else row.branch,
                    prediction, proposed=end==K-1,
                    accepted_stage=K-1 if end==S-1 and prediction==row.token+1 else None))
            return results
    ex = Executor()
    actual = continue_pipelined(1, 14, ex)
    assert actual == (list(range(1,15)) if not reject else [1,2,3,4,*range(99,109)])
    assert any(all(item in batch for item in [(1,K),(2,K),(3,K)]) for batch in ex.batches)
