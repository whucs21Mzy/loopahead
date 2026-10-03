"""Bounded continuation drafts preserve ordinary ancestry and final authority."""

from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree, EchoQ1TwoTierMemory
from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
from sglang_recurrent.loopspec.pipeline import (
    PipelineLane, PipelineResult, PipelineSchedule, PrefetchedQ1Node,
    _fill_raven_ordinary_q1_suffix, continue_pipelined,
)
from sglang_recurrent.loopspec.request import Q1TreeVerification


def test_real_constructor_reaches_tail_capture_validation(monkeypatch):
    """Do not hide constructor-only errors behind __new__ CPU fixtures."""
    class CaptureBoundary(Exception):
        pass
    def capture_width(nodes):
        assert nodes == 4
        raise CaptureBoundary
    monkeypatch.setenv('LOOPSPEC_Q1_TREE_TAIL_BRIDGE_NODES', '4')
    monkeypatch.setenv('LOOPSPEC_Q1_TREE_TAIL_BRIDGE_MIN_PATH', '3')
    runner = NS(pipeline_schedule=PipelineSchedule(32, 8, 2),
        decode_cuda_graph_runner=NS(manages_recurrent_mapping=lambda _: True,
                                    q1_tree_graph_width=capture_width))
    with pytest.raises(CaptureBoundary):
        LosslessLoopSpecExecutor(runner, [1, 2], 64, echo_ngram=10,
            echo_q1_tree_nodes=16, echo_q1_tree_depth=14, should_stop=lambda _: False)


class History:
    """CPU retrieval fixture; inserted history remains separately observable."""

    def __init__(self, continuation=()):
        self.continuation = tuple(continuation)
        self.inserted = []

    def insert(self, tokens):
        self.inserted.append(tuple(tokens))

    def build(self):
        pass

    def reset_to_root(self):
        pass

    def trans_tokens(self, tokens):
        self.scanned = tuple(tokens)

    def retrieve(self, root, budget, is_chain):
        tokens = list((root,) + self.continuation)[:budget]
        count = len(tokens)
        return NS(candidates=[tokens], tree_candidates=tokens,
                  position_ids=list(range(count)), retrieve_indices=[list(range(count))],
                  attn_mask=[[int(j <= i) for j in range(count)] for i in range(count)])


def executor_and_tail(continuation=(13, 14, 15, 16)):
    ex = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
    ex.schedule = PipelineSchedule(16, 2, 4)
    ex.tree_automaton = History(continuation)
    ex.tree_memory = EchoQ1TwoTierMemory(ex.tree_automaton, [1, 2, 3], 3)
    ex.tree_memory.retrieve_history = Mock(wraps=ex.tree_memory.retrieve_history)
    ex.metrics = dict(pipeline_cycles=5)
    ex.max_new_tokens = 64
    ex._tree_root_policy = 'birth'
    ex._tree_ancestor_policy = 'q2_consistent'
    ex._tree_ancestor_counts = Counter()
    ex._tree_committed_length = 1
    ex._tree_committed_context = (1, 2, 3)
    ex._q1_tree_tail_bridge_nodes = 4
    ex._q1_tree_tail_bridge_min_path = 3
    ex._q1_tree_logit_only_min_path = 0
    ex._q1_tree_rebuild_links = ex._q1_tree_match_tail = False
    ex._q1_tree_coverage = Counter()
    ex._q1_tree_yield_gate = NS(should_launch=lambda _: True)
    ex.echo_q1_tree_warmup_tokens = 0
    ex.echo_q1_tree_min_history_support = 1
    ex.echo_q1_tree_block_ready_gate = False
    ex.q1_tree_skipped_no_history = ex.q1_tree_skipped_low_support = 0
    ex.q1_tree_skipped_low_yield = ex.q1_tree_skipped_prefix_gap = 0
    ex.echo_q1_tree_depth = 16
    ex.echo_q1_tree_nodes = 32
    ex.echo_q1_tree_layout = 'chain'
    ex.echo_q1_tree_rebalance16 = False
    ex.echo_q1_tree_history_chain = True
    ex.echo_q1_tree_expansion_breadth = 2
    ex.echo_q1_tree_spine_reserve = 0
    ex.echo_q1_tree_shape_stats = False
    ex.echo_q1_block_bonus_tree_cache = False
    ex._q1_tree_budget = None
    ex._q1_tree_future_mode = 'off'
    ex.q1_tree_context_refill_nodes = ex.q1_tree_spine_added_nodes = 0
    ex.q1_tree_context_cache_hits = ex.q1_tree_branch_overlay_hits = 0
    ex.q1_tree_seconds = ex.q1_tree_launch_host_seconds = 0.
    ex.request = NS(prefill_len=2, has_pre_attention=False, has_post_attention=False,
                    launch_q1_tree=Mock(return_value=NS()))
    grandparent = PipelineLane(8, 2, 10, state=10, branch=2,
        context=(1, 2, 3, 10), first_token=11)
    parent = PipelineLane(8, 3, 11, state=11, branch=3, parent_branch=2,
        context=grandparent.context + (11,), first_token=12)
    tail = PipelineLane(0, 4, 12, branch=4, parent_branch=3,
        origin_stage=ex.schedule.proposal_stage, context=parent.context + (12,),
        q1_continuation_inputs=2)
    ex._tree_known_lanes = {lane.branch: lane for lane in (grandparent, parent, tail)}
    return ex, tail


def test_bridge_uses_actual_tail_input_and_context_without_promoting_history():
    ex, tail = executor_and_tail()
    before = (list(ex.tree_automaton.inserted), list(ex.tree_memory.committed_tokens),
              dict(ex.tree_memory.verified_context_support))
    assert ex.tree_memory.history_support(tail.context) == 0
    assert ex.should_prefetch_q1_tree(tail)
    context, buffer, _, budget = tail.q1_tail_bridge_plan
    tree = EchoQ1Tree.from_buffer(buffer, tail.token)
    assert context == tail.context == (1, 2, 3, 10, 11, 12)
    assert tree.tokens == (12, 13, 14, 15)
    assert tree.paths == ((0, 1, 2, 3),)
    assert budget == 4
    ex.tree_memory.retrieve_history.assert_called_once_with(tail.context, 4, True,
        rebuild_links=False, tail_match=False)
    assert ex._tree_ancestor_counts['agreeing_edges'] == 2
    assert tail.stage == 0 and tail.state is None
    assert (ex.tree_automaton.inserted, ex.tree_memory.committed_tokens,
            dict(ex.tree_memory.verified_context_support)) == before


@pytest.mark.parametrize('change', ['unmarked', 'singleton', 'progressed', 'state', 'cached', 'disabled'])
def test_tail_exception_does_not_disable_no_history_gate_globally(change):
    ex, tail = executor_and_tail()
    if change == 'unmarked':
        tail.q1_continuation_inputs = 0
    elif change == 'singleton':
        tail.q1_continuation_inputs = 1
    elif change == 'progressed':
        tail.stage = ex.schedule.step_size
    elif change == 'state':
        tail.state = 99
    elif change == 'cached':
        tail.prefetched_q1 = PrefetchedQ1Node(12, 99, 13, 199)
    else:
        ex._q1_tree_tail_bridge_nodes = 0
    assert not ex.should_prefetch_q1_tree(tail)
    assert ex.q1_tree_skipped_no_history == 1
    assert tail.q1_tail_bridge_plan is None
    ex.tree_memory.retrieve_history.assert_not_called()


@pytest.mark.parametrize('gate', ['ancestor', 'prefix', 'yield', 'parent', 'lease', 'pending_block'])
def test_bridge_respects_ancestor_and_shared_arena_dependencies(gate):
    ex, tail = executor_and_tail()
    if gate == 'ancestor':
        ex._tree_known_lanes[2].second_token = 99
    elif gate == 'prefix':
        ex._tree_committed_context = (9, 2, 3)
    elif gate == 'yield':
        ex._q1_tree_yield_gate.should_launch = lambda _: False
    elif gate == 'parent':
        ex._q1_tree_parent_gate = NS(should_launch=lambda: False)
    elif gate == 'lease':
        ex._deferred_q1_bonus = object()
    else:
        tail.index += 1
        tail.context = tail.context[:-1] + (88, tail.token)
        tail.q1_block_bonus_candidate = True
    assert not ex.should_prefetch_q1_tree(tail)
    assert tail.q1_tail_bridge_plan is None
    ex.tree_memory.retrieve_history.assert_not_called()
    if gate in ('ancestor', 'prefix'):
        assert ex._tree_ancestor_counts['conflict_skipped'] == 1
    if gate == 'pending_block':
        assert ex._tree_ancestor_counts['pending_block_skipped'] == 1


@pytest.mark.parametrize('cap', [0, 1, 2, 3, 4, 8])
@pytest.mark.parametrize('source', ['remaining', 'depth'])
def test_bridge_budget_four_minimum_three_respects_available_capacity(cap, source):
    ex, tail = executor_and_tail()
    if source == 'remaining':
        ex.max_new_tokens = tail.index + cap
    else:
        ex.echo_q1_tree_depth = cap
    admitted = ex.should_prefetch_q1_tree(tail)
    assert admitted == (cap >= 3)
    if admitted:
        assert tail.q1_tail_bridge_plan[3] == min(cap, 4)
    else:
        assert tail.q1_tail_bridge_plan is None
        assert ex._q1_tree_coverage['tail_bridge_short'] == 1
        ex.tree_memory.retrieve_history.assert_not_called()


@pytest.mark.parametrize('continuation,admitted', [((), False), ((13,), False), ((13, 14), True)])
def test_bridge_admission_requires_three_consecutive_candidate_inputs(continuation, admitted):
    ex, tail = executor_and_tail(continuation)
    assert ex.should_prefetch_q1_tree(tail) == admitted
    assert (tail.q1_tail_bridge_plan is not None) == admitted
    assert ex._q1_tree_coverage['tail_bridge_short'] == (not admitted)
    ex.request.launch_q1_tree.assert_not_called()


def test_branch_local_logits_can_extend_cpu_bridge_without_global_history():
    ex, tail = executor_and_tail(())
    tail.q1_tree_logit_overlay = (
        ((10, 11, 12), (13,), 5), ((11, 12, 13), (14,), 5))
    assert ex.should_prefetch_q1_tree(tail)
    assert EchoQ1Tree.from_buffer(tail.q1_tail_bridge_plan[1], 12).tokens == (12, 13, 14)
    assert ex.tree_memory.history_support(tail.context) == 0
    assert ex.tree_memory.context_cache_size == 0


def test_launch_consumes_prepared_candidate_once_with_actual_small_gpu_budget(monkeypatch):
    ex, tail = executor_and_tail()
    assert ex.should_prefetch_q1_tree(tail)
    prepared = tail.q1_tail_bridge_plan
    refill = Mock(side_effect=AssertionError('prepared bridge must not refill again'))
    monkeypatch.setattr('sglang_recurrent.loopspec.executor.refill_tree_with_context_logits', refill)
    tree, pending = ex.launch_prefetch_q1_tree(tail, max_accept=12)
    args, kwargs = ex.request.launch_q1_tree.call_args
    assert args == (tail, tree)
    assert kwargs['requested_budget'] == 4 and kwargs['max_accept'] == 4
    assert tree.tokens == tuple(prepared[1].tree_candidates)
    assert tree.node_count <= 4
    assert pending.future_root_lane is tail and pending.future_root_context == tail.context
    assert tail.q1_tail_bridge_plan is None
    assert ex._q1_tree_coverage['tail_bridge_calls'] == 1
    assert ex._q1_tree_coverage['tail_bridge_candidate_nodes'] == tree.node_count
    assert ex.tree_memory.retrieve_history.call_count == 1
    refill.assert_not_called()
    assert tail.stage == 0 and tail.state is None


@pytest.mark.parametrize('change', ['context', 'stage', 'state'])
def test_staged_bridge_cannot_launch_after_root_identity_or_progress_changes(change):
    ex, tail = executor_and_tail()
    assert ex.should_prefetch_q1_tree(tail)
    if change == 'context':
        tail.context = (99,) + tail.context[1:]
    elif change == 'stage':
        tail.stage = 2
    else:
        tail.state = 100
    with pytest.raises(RuntimeError, match='identity/progress'):
        ex.launch_prefetch_q1_tree(tail, max_accept=4)
    ex.request.launch_q1_tree.assert_not_called()


@pytest.mark.parametrize('K', [1, 2, 4, 8, 16])
@pytest.mark.parametrize('cached_width', [1, 2, 4])
def test_cached_suffix_marks_only_uncomputed_tail_for_generic_k(K, cached_width, monkeypatch):
    monkeypatch.setenv('LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS', 'full')
    nodes = tuple(PrefetchedQ1Node(token, token, token + 1, token + 100)
                  for token in range(2, 2 + cached_width))
    parent = PipelineLane(K, 1, 1, state=1, branch=0, first_token=2, context=(1,))
    head = PipelineLane(0, 2, 2, state=2, branch=1, parent_branch=0,
        origin_stage=K - 1, context=(1, 2), prefetched_q1=nodes[0],
        prefetched_q1_suffix=nodes[1:])
    ex = NS(ordinary_causal_active=True,
        schedule=PipelineSchedule(8 * K, K, 4, live_row_capacity=64),
        _pending_raven_q1_blocks={}, q1_tree_reused_rows=0, ordinary_causal_births=0,
        materialize_prefetched_q1=Mock(), should_prefetch_q1_tree=lambda _: False)
    following, parents = [parent, head], {0: None, 1: 0}
    _fill_raven_ordinary_q1_suffix(ex, following, parents, 2, 32)
    tail = following[-1]
    assert tail.q1_continuation_inputs == (cached_width if cached_width >= 2 else 0)
    assert tail.stage == 0 and tail.state is None and tail.prefetched_q1 is None
    assert tail.token == cached_width + 2 and tail.context == tuple(range(1, tail.token + 1))
    assert all(row.q1_continuation_inputs == 0 for row in following[:-1])
    assert all(row.stage == K for row in following[:-1])
    assert all(row.raven_block_tail_prediction is None for row in following)
    assert ex.q1_tree_reused_rows == cached_width


@pytest.mark.parametrize('cohort_root,expected', [(1, 2), (2, 0)])
def test_suffix_provenance_counts_already_consumed_main_root_but_not_singleton(cohort_root, expected):
    node = PrefetchedQ1Node(2, 2, 3, 102, coverage_cohort=(0, cohort_root))
    parent = PipelineLane(2, 1, 1, state=1, branch=0, first_token=2, context=(1,))
    head = PipelineLane(0, 2, 2, state=2, branch=1, parent_branch=0, origin_stage=1,
        context=(1, 2), prefetched_q1=node)
    ex = NS(ordinary_causal_active=True,
        schedule=PipelineSchedule(16, 2, 4, live_row_capacity=64),
        _pending_raven_q1_blocks={}, q1_tree_reused_rows=0, ordinary_causal_births=0,
        materialize_prefetched_q1=Mock(), should_prefetch_q1_tree=lambda _: False)
    following = [parent, head]
    _fill_raven_ordinary_q1_suffix(ex, following, {0: None, 1: 0}, 2, 32)
    assert following[-1].index == 3
    assert following[-1].q1_continuation_inputs == expected


def test_ordinary_q2_and_final_children_do_not_inherit_continuation_marker(monkeypatch):
    monkeypatch.setenv('LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS', 'full')

    class Executor:
        schedule = PipelineSchedule(8, 1, 4, live_row_capacity=64)
        ordinary_causal_active = True
        ordinary_causal_births = q1_tree_reused_rows = 0
        _pending_raven_q1_blocks = {}

        def __init__(self):
            self.seen = []

        def should_stop(self, _):
            return False

        def retain_branches(self, *args):
            pass

        def materialize_prefetched_q1(self, lane):
            pass

        def should_prefetch_q1_tree(self, lane):
            return False

        def forward(self, lanes):
            results = []
            for lane in lanes:
                self.seen.append((lane.token, lane.origin_stage, lane.q1_continuation_inputs))
                if lane.token == 1 and lane.stage == 0:
                    lane.prefetched_q1_suffix = tuple(
                        PrefetchedQ1Node(token, token, token + 1, token + 100)
                        for token in (2, 3))
                final = lane.stage == 7
                q2_alternative = lane.token == 4 and lane.stage == 3
                prediction = (99 if lane.token == 4 and final else
                              98 if q2_alternative else lane.token + 1)
                results.append(PipelineResult(lane.state or lane.branch, prediction,
                    proposed=lane.stage == 0 or q2_alternative,
                    proposal_action='argmax' if q2_alternative else None,
                    accepted_stage=0 if final and prediction == lane.token + 1 else None))
            return results

    ex = Executor()
    assert continue_pipelined(1, 7, ex) == [1, 2, 3, 4, 99, 100, 101]
    assert (4, 0, 2) in ex.seen
    assert any(token == 5 for token, _, _ in ex.seen)
    assert any(token == 98 and origin == 3 for token, origin, _ in ex.seen)
    assert any(token == 99 and origin == 7 for token, origin, _ in ex.seen)
    assert all(marker == 0 for token, _, marker in ex.seen if token in (5, 98, 99))


@pytest.mark.parametrize('candidate,limit', [((12,), 4), ((12, 13), 4), ((12, 13, 14), 2)])
def test_short_bonus_candidate_releases_reservations_without_launch(candidate, limit, monkeypatch):
    ex, root = executor_and_tail()
    root.pending_q1_tree_max_accept = 8
    verified = Q1TreeVerification(NS(tokens=(12, 13), next_token=14),
        torch.ones(2, 3), ((13,), (14,)), (1, 2), injected=torch.ones(2, 3))
    reservations = (('pre', 0, (100, 101, 102, 103), None),)
    pending = NS(bonus_prepared=False, bonus_reservation_ready=object(),
        bonus_reservations=reservations, future_root_lane=root, host_wait_seconds=0.,
        prepared_verification=None, bonus_pending=None)
    stream = NS(wait_event=Mock())
    ex._q1_tree_bonus_probe_min = 2
    ex._q1_tree_bonus_min_candidate_path = 3
    ex.q1_tree_host_wait_seconds = 0.
    ex._bonus_probe_tree = Mock(return_value=(EchoQ1Tree.from_chain(candidate), limit))
    ex.request = NS(runner=NS(decode_cuda_graph_runner=NS(q1_tree_stream=stream)),
        finish_q1_tree=Mock(return_value=verified), release_q1_bonus_roles=Mock(),
        launch_q1_tail_bonus=Mock(), queue_q1_tree_selection=Mock())
    monkeypatch.setattr(torch.cuda, 'stream', lambda _: nullcontext())
    ex.prepare_prefetch_q1_bonus((None, pending))
    assert pending.bonus_candidate_rejected and pending.bonus_prepared
    assert pending.bonus_reservations == () and pending.bonus_pending is None
    ex.request.release_q1_bonus_roles.assert_called_once_with(reservations)
    ex.request.launch_q1_tail_bonus.assert_not_called()
    ex.request.queue_q1_tree_selection.assert_not_called()
    assert ex._q1_tree_coverage['bonus_candidate_short'] == 1
    assert ex._q1_tree_coverage['bonus_unused_roles'] == 4
    with pytest.raises(RuntimeError, match='twice'):
        ex.prepare_prefetch_q1_bonus((None, pending))
    assert ex.request.release_q1_bonus_roles.call_count == 1
