"""Actual cached-result consumption publishes existing q1 rows, without CUDA."""
import pytest

from sglang_recurrent.loopspec.echo_tree import EchoQ1TwoTierMemory
from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
from sglang_recurrent.loopspec.pipeline import (
    PipelineLane, PipelineSchedule, PrefetchedQ1Node, _inherit_q1_tree_overlay,
)


class Automaton:
    def __init__(self): self.inserted = []
    def insert(self, tokens): self.inserted.append(tuple(tokens))
    def build(self): pass


def setup(*, delay=0, online=True, promote=True, overlay=True, stages=32, step=8):
    ex = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
    ex.echo_q1_tree = True
    ex.tree_memory = EchoQ1TwoTierMemory(Automaton(), (1, 2, 3, 7), 3,
        online_updates=online, promote_topk=promote, allow_branch_overlay=overlay)
    ex.echo_q1_tree_overlay_delay_cycles = delay
    ex.metrics = {'pipeline_cycles': 5}  # cached assembly is AFTER cycle increment
    ex.schedule = PipelineSchedule(stages, step)
    cached = PrefetchedQ1Node(7, 70, 8, 170, q1_topk=(8, 9))
    lane = PipelineLane(0, 1, 7, state=70, branch=2, context=(1, 2, 3, 7), prefetched_q1=cached)
    uses = []
    ex.record_tree_cache_use = lambda row: uses.append(row.prefetched_q1)
    return ex, lane, cached, uses


@pytest.mark.parametrize('stages,step', [(4, 1), (16, 2), (32, 8), (64, 16)])
@pytest.mark.parametrize('delay', [0, 2])
def test_cached_root_publication_has_ordinary_cycle_visibility_and_reaches_child(stages, step, delay):
    ex, lane, cached, uses = setup(delay=delay, stages=stages, step=step)
    history = list(ex.tree_memory.automaton.inserted)
    result = ex._consume_cached_q1_result(lane)
    assert (result.state, result.prediction, result.proposed) == (70, 8, True)
    assert uses == [cached] and lane.prefetched_q1 is None and lane.q1_topk == (8, 9)
    child = PipelineLane(0, 2, 8, parent_branch=2, branch=3, context=lane.context + (8,))
    _inherit_q1_tree_overlay(ex, lane, child)
    assert child.q1_tree_logit_overlay == (((2, 3, 7), (8, 9), 5 + delay),)
    assert ex.tree_memory.lookup_topk(lane.context, child.q1_tree_logit_overlay,
        current_cycle=4 + delay, record_lookup=False) == (None, None)
    assert ex.tree_memory.lookup_topk(lane.context, child.q1_tree_logit_overlay,
        current_cycle=5 + delay) == ((8, 9), 'overlay')
    # A parent's logits are NOT the bonus child's own logits or KV/state.
    assert ex.tree_memory.lookup_topk(child.context, child.q1_tree_logit_overlay,
        current_cycle=5 + delay) == (None, None)
    assert child.state is None and child.prefetched_q1 is None
    assert ex.tree_memory.automaton.inserted == history
    assert ex.tree_memory.promoted_topk_rows == 0
    assert not ex.tree_memory._topk_by_context


@pytest.mark.parametrize('flags', [dict(online=False), dict(promote=False), dict(overlay=False)])
def test_cached_publication_respects_update_ablation_flags(flags):
    ex, lane, cached, uses = setup(**flags)
    ex._consume_cached_q1_result(lane)
    assert lane.q1_topk == cached.q1_topk and uses == [cached]
    assert lane.q1_tree_logit_overlay == ()


def test_cached_publication_deduplicates_existing_visible_root_row():
    ex, lane, cached, _ = setup()
    # Early bonus join already published this root at this cycle.
    ex.metrics['pipeline_cycles'] = 4
    ex.extend_q1_tree_overlay(lane, cached)
    ex.metrics['pipeline_cycles'] = 5
    before = lane.q1_tree_logit_overlay
    ex._consume_cached_q1_result(lane)
    assert lane.q1_tree_logit_overlay == before


def test_cached_publication_rejects_wrong_token_before_publishing():
    ex, lane, cached, uses = setup()
    lane.token = 999
    with pytest.raises(RuntimeError, match='cached q1 token'):
        ex._consume_cached_q1_result(lane)
    assert lane.prefetched_q1 is cached and lane.q1_topk == ()
    assert lane.q1_tree_logit_overlay == () and uses == []


def test_cached_consumption_is_wired_into_runtime():
    import inspect
    source = inspect.getsource(LosslessLoopSpecExecutor._forward_runtime)
    assert 'results.append(self._consume_cached_q1_result(lane))' in source


def test_root_coverage_keeps_actual_cached_context_without_another_readout():
    ex, lane, cached, uses = setup()
    ex._q1_tree_reserve_policy = 'root_cover'
    ex._consume_cached_q1_result(lane)
    entry = lane.q1_tree_logit_overlay[-1]
    assert entry.context == lane.context and uses == [cached]
    evidence = ex.tree_memory.lookup_topk_evidence(lane.context, (entry,), current_cycle=5)
    assert evidence.scope == 'full_context' and evidence.matched_tokens == len(lane.context)
    # Same n-gram suffix does not mean the same complete model input.
    alias = (99,) + lane.context[1:]
    approximate = ex.tree_memory.lookup_topk_evidence(alias, (entry,), current_cycle=5)
    assert approximate.scope == 'context_key'
    assert approximate.row == evidence.row
    assert ex.tree_memory.promoted_topk_rows == 0


def test_root_coverage_republishes_equal_bounded_row_for_a_different_context():
    ex, lane, cached, _ = setup()
    ex._q1_tree_reserve_policy = 'root_cover'
    ex.extend_q1_tree_overlay(lane, cached)
    original = lane.q1_tree_logit_overlay[-1]
    lane.context = (99,) + lane.context[1:]
    ex.extend_q1_tree_overlay(lane, cached)
    assert len(lane.q1_tree_logit_overlay) == 2
    assert lane.q1_tree_logit_overlay[-1].context == lane.context
    assert original.context != lane.context
