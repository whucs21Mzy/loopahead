"""CPU executor integration: short aliases are proposals, never verified state."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_q1_continuation_bridge import executor_and_tail

from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree
from sglang_recurrent.loopspec.tail_candidates import TailCandidateIndex


HISTORY = (99, 11, 12, 13, 14, 15)


def setup(source='history', history=HISTORY, *, min_support=1, continuation=()):
    ex, tail = executor_and_tail(continuation)
    ex._tail_source_mode = source
    ex._tail_candidate_index = TailCandidateIndex(history, ngram=10,
        min_suffix=2, max_suffix=3, min_support=min_support, min_confidence=0.75)
    return ex, tail


def short_overlay(tokens=(13, 14, 15), *, cycle=5):
    # Each key matches two suffix tokens, but NOT the exact three-token key
    # consumed by the normal contextual refill. They cannot fabricate an
    # exact-context logit-cache hit.
    previous, current = 11, 12
    rows = []
    for offset, token in enumerate(tokens):
        rows.append(((900 + offset, previous, current), (token, 888), cycle))
        previous, current = current, token
    return tuple(rows)


def prepared_tokens(tail):
    return EchoQ1Tree.from_buffer(tail.q1_tail_bridge_plan[1], tail.token).tokens


def test_missing_long_context_old_bridge_fails_short_history_source_supplies_real_tail():
    old, old_tail = executor_and_tail(())
    assert not old.should_prefetch_q1_tree(old_tail)
    ex, tail = setup()
    before = (tuple(ex._tail_candidate_index.committed_tokens),
              tuple(ex.tree_memory.committed_tokens), ex.tree_memory.context_cache_size,
              list(ex.tree_automaton.inserted))
    assert ex.should_prefetch_q1_tree(tail)
    assert prepared_tokens(tail) == (12, 13, 14, 15)
    assert tail.context == (1, 2, 3, 10, 11, 12)
    assert tail.q1_tail_candidate_sources == ('root', 'history', 'history', 'history')
    assert ex._q1_tree_coverage['tail_source_attempts'] == 1
    assert ex._q1_tree_coverage['tail_source_selected'] == 1
    assert ex._q1_tree_coverage['tail_source_candidate_inputs'] == 4
    assert ex.tree_memory.history_support(tail.context) == 0
    assert before == (tuple(ex._tail_candidate_index.committed_tokens),
                      tuple(ex.tree_memory.committed_tokens), ex.tree_memory.context_cache_size,
                      ex.tree_automaton.inserted)
    assert tail.stage == 0 and tail.state is None and tail.prefetched_q1 is None
    ex.request.launch_q1_tree.assert_not_called()


@pytest.mark.parametrize('source', ['history', 'hybrid', 'q1_local'])
def test_source_provenance_survives_actual_launch_with_four_row_budget(source):
    ex, tail = setup(source)
    if source != 'history':
        tail.q1_tree_logit_overlay = short_overlay()
    assert ex.should_prefetch_q1_tree(tail)
    sources = tail.q1_tail_candidate_sources
    tree, pending = ex.launch_prefetch_q1_tree(tail, max_accept=12)
    args, kwargs = ex.request.launch_q1_tree.call_args
    assert args == (tail, tree)
    assert kwargs['requested_budget'] == kwargs['max_accept'] == 4
    assert tree.tokens == (12, 13, 14, 15)
    assert pending.tail_candidate_sources == sources
    assert pending.future_root_lane is tail and pending.future_root_context == tail.context
    assert tail.q1_tail_bridge_plan is None
    assert ex.tree_memory.retrieve_history.call_count == 1
    assert ex.q1_tree_context_cache_hits == ex.q1_tree_branch_overlay_hits == 0
    assert tail.stage == 0 and tail.state is None


@pytest.mark.parametrize('source', ['hybrid', 'q1_local'])
def test_only_supplied_branch_visible_q1_rows_enable_missing_history(source):
    ex, tail = setup(source, ())
    tail.q1_tree_logit_overlay = short_overlay(cycle=7)
    assert not ex.should_prefetch_q1_tree(tail)  # Current visibility cycle = 6.
    assert ex._q1_tree_coverage['tail_source_q1_delayed_rows'] == 3
    assert ex._q1_tree_coverage['tail_source_selected'] == 0
    assert tail.q1_tail_bridge_plan is None
    ex.metrics['pipeline_cycles'] = 6
    assert ex.should_prefetch_q1_tree(tail)
    assert prepared_tokens(tail) == (12, 13, 14, 15)
    assert tail.q1_tail_candidate_sources == ('root',) + ('q1_local',) * 3
    assert ex._q1_tree_coverage['tail_source_q1_only_enables'] == 1
    assert ex.tree_memory.context_cache_size == 0
    # The index does not retain another branch's proposed observations.
    other, other_tail = setup(source, ())
    other._tail_candidate_index = ex._tail_candidate_index
    assert not other.should_prefetch_q1_tree(other_tail)


@pytest.mark.parametrize('disabled', ['online_updates', 'promote_topk', 'allow_branch_overlay'])
def test_history_only_or_disabled_overlay_cannot_leak_branch_aliases(disabled):
    ex, tail = setup('q1_local', ())
    tail.q1_tree_logit_overlay = short_overlay()
    setattr(ex.tree_memory, disabled, False)
    assert not ex.should_prefetch_q1_tree(tail)
    assert ex._q1_tree_coverage['tail_source_q1_visible_rows'] == 0
    assert ex._q1_tree_coverage['tail_source_q1_only_enables'] == 0


@pytest.mark.parametrize('source', ['history', 'hybrid', 'q1_local'])
def test_minimum_source_support_rejects_single_observation(source):
    ex, tail = setup(source, min_support=2)
    tail.q1_tree_logit_overlay = short_overlay()
    assert not ex.should_prefetch_q1_tree(tail)
    assert tail.q1_tail_bridge_plan is None
    assert ex._q1_tree_coverage['tail_source_selected'] == 0
    ex.request.launch_q1_tree.assert_not_called()


@pytest.mark.parametrize('source', ['history', 'hybrid', 'q1_local'])
def test_conflicting_short_suffix_evidence_cannot_force_admission(source):
    ex, tail = setup(source, (99, 11, 12, 13, 88, 11, 12, 44))
    tail.q1_tree_logit_overlay = (
        ((900, 11, 12), (13,), 5), ((901, 11, 12), (44,), 5))
    assert not ex.should_prefetch_q1_tree(tail)
    assert tail.q1_tail_bridge_plan is None
    assert ex._q1_tree_coverage['tail_source_selected'] == 0
    assert ex._q1_tree_coverage['tail_source_history_ambiguous' if source == 'history'
                                 else 'tail_source_q1_ambiguous'] == 1


@pytest.mark.parametrize('kind,history,local_tokens,metric', [
    ('new', (), (13, 14, 15), 'tail_source_q1_only_enables'),
    ('changed', HISTORY, (77, 78, 79), 'tail_source_q1_changes_chain'),
    ('redundant', HISTORY, (13, 14, 15), 'tail_source_q1_redundant_chain'),
])
def test_hybrid_counterfactual_separates_new_changed_and_redundant_chain(kind, history, local_tokens, metric):
    ex, tail = setup('hybrid', history)
    tail.q1_tree_logit_overlay = short_overlay(local_tokens)
    assert ex.should_prefetch_q1_tree(tail)
    assert prepared_tokens(tail) == (12,) + local_tokens
    assert ex._q1_tree_coverage[metric] == 1
    counters = ['tail_source_q1_only_enables', 'tail_source_q1_changes_chain',
                'tail_source_q1_redundant_chain']
    assert sum(ex._q1_tree_coverage[key] for key in counters) == 1
    assert ex._q1_tree_coverage['tail_source_selected'] == 1


def test_sufficient_original_chain_keeps_old_path_and_skips_new_index():
    ex, tail = setup('hybrid', continuation=(51, 52, 53))
    tail.q1_tree_logit_overlay = short_overlay()
    assert ex.should_prefetch_q1_tree(tail)
    assert prepared_tokens(tail) == (12, 51, 52, 53)
    assert ex._q1_tree_coverage['tail_source_attempts'] == 0
    assert tail.q1_tail_candidate_sources == ()
    _, pending = ex.launch_prefetch_q1_tree(tail, max_accept=4)
    assert pending.tail_candidate_sources == ()
