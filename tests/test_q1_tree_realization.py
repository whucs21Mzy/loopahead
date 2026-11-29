"""Draft-only quality changes never authorize tokens or expand GPU budgets."""
from types import SimpleNamespace as NS
import pytest

from loopahead.engine.draft_tree import (
    DraftTree, CandidateMemory, refill_tree_with_context_logits)


class Automaton:
    def __init__(self):
        self.inserted = []
    def insert(self, tokens):
        self.inserted.append(tuple(tokens))
    def build(self):
        pass


@pytest.mark.parametrize('priority', [False, True])
@pytest.mark.parametrize('budget', [1, 3, 8])
def test_strict_chain_prunes_conflicting_history_and_does_not_fill_side_branches(priority, budget):
    class Memory:
        def lookup_topk(self, context, overlay):
            return ((context[-1] + 1, 99), 'committed') if len(context) < 6 else (None, None)
    history = NS(candidates=[[3, 50, 51], [3, 80, 81]])
    result, stats = refill_tree_with_context_logits(history,
        root_token=3, context=(1, 2, 3), memory=Memory(), branch_overlay=(),
        max_nodes=budget, breadth=1, spine_first=True, max_depth=8,
        spine_reserve_nodes=0, q1_priority=priority, strict_chain=True,
        collect_shape_stats=True, collect_rank_stats=True)
    tree = DraftTree.from_buffer(result, 3)
    assert len(result.candidates) == 1 and tree.node_count <= budget
    assert result.candidates[0][:min(budget, 3)] == ([3, 4, 5] if priority else [3, 50, 51])[:budget]
    assert stats.branching_points == stats.non_spine_nodes == 0
    assert stats.main_spine_nodes == tree.node_count
    assert stats.leaf_nodes == 1 and stats.max_depth == tree.node_count
    assert history.candidates == [[3, 50, 51], [3, 80, 81]]


def test_strict_chain_keeps_short_path_when_q1_and_history_end():
    class Memory:
        def lookup_topk(self, context, overlay):
            return ((9, 90), 'committed') if context == (1, 2, 3) else (None, None)
    result, stats = refill_tree_with_context_logits(NS(candidates=[[3, 50, 51]]),
        root_token=3, context=(1, 2, 3), memory=Memory(), branch_overlay=(),
        max_nodes=8, breadth=1, spine_first=True, max_depth=8,
        spine_reserve_nodes=0, q1_priority=True, strict_chain=True, collect_shape_stats=True)
    assert result.candidates == [[3, 9]]
    assert stats.branching_points == stats.non_spine_nodes == 0


def test_fresh_q1_spine_can_reclaim_full_stale_history_budget():
    class Memory:
        rows = {(1, 2, 3): (9,), (1, 2, 3, 9): (10,),
                (1, 2, 3, 9, 10): (11,), (1, 2, 3, 9, 10, 11): (12,)}
        def lookup_topk(self, context, overlay):
            row = self.rows.get(context)
            return row, 'overlay' if row else None
    kwargs = dict(root_token=3, context=(1, 2, 3), memory=Memory(), branch_overlay=(),
                  max_nodes=6, breadth=2, spine_first=True, max_depth=6,
                  spine_reserve_nodes=1, collect_shape_stats=True)
    history = NS(candidates=[[3, 4, 5, 6, 7, 8]], tree_candidates=[3, 4, 5, 6, 7, 8],
                 position_ids=list(range(6)), retrieve_indices=[list(range(6))],
                 attn_mask=[[int(j <= i) for j in range(6)] for i in range(6)])
    old, _ = refill_tree_with_context_logits(history, **kwargs)
    new, stats = refill_tree_with_context_logits(history, q1_priority=True, **kwargs)
    old_tree, new_tree = DraftTree.from_buffer(old, 3), DraftTree.from_buffer(new, 3)
    predictions = {3: 9, 9: 10, 10: 11, 11: 12, 12: 13}
    length = lambda tree: len(tree.select_greedy_path_from_predictions(
        [predictions.get(token, -1) for token in tree.tokens]).tokens)
    assert length(old_tree) == 1 and length(new_tree) == 5
    assert new_tree.node_count == 6 and max(new_tree.depths) < 6
    assert 4 in new_tree.tokens  # history alternative was not globally deleted
    assert stats.history_evicted_nodes == 4 and stats.spine_added_nodes == 4
    assert stats.priority_overrides == 1
    assert history.candidates == [[3, 4, 5, 6, 7, 8]]


@pytest.mark.parametrize('budget', [1, 2, 4, 8, 16])
def test_priority_preserves_closed_ancestors_and_gpu_node_budget(budget):
    class Memory:
        def lookup_topk(self, context, overlay):
            return (context[-1] + 1, 99), 'committed'
    buffer, _ = refill_tree_with_context_logits(NS(candidates=[[3, 50, 51]]),
        root_token=3, context=(1, 2, 3), memory=Memory(), branch_overlay=(),
        max_nodes=budget, breadth=2, spine_first=True, max_depth=5,
        spine_reserve_nodes=0, q1_priority=True)
    tree = DraftTree.from_buffer(buffer, 3)
    assert 1 <= tree.node_count <= budget and max(tree.depths) < 5


def test_q1_suffix_fallback_needs_agreement_and_does_not_promote_speculation():
    memory = CandidateMemory(Automaton(), [1, 2, 3, 4], 4,
        suffix_backoff=2, suffix_min_support=2)
    memory.commit((1, 2, 3, 4), (10, 11), 10)
    memory.commit((1, 2, 3, 4), (10, 11), 10)
    assert memory.lookup_topk((8, 9, 3, 4)) == (None, None)
    memory.commit((5, 6, 3, 4), (10, 12), 10)
    before = list(memory.automaton.inserted)
    assert memory.lookup_topk((8, 9, 3, 4)) == ((10, 12), 'backoff')
    assert memory.automaton.inserted == before
    assert memory.lookup_topk((1, 2, 3, 4)) == ((10, 11), 'committed')
    overlay = ((memory.context_key((8, 9, 3, 4)), (20,), 5),)
    assert memory.lookup_topk((8, 9, 3, 4), overlay, current_cycle=5) == ((20,), 'overlay')
    assert memory.lookup_topk((8, 9, 3, 4), overlay, current_cycle=4) == ((10, 12), 'backoff')
    memory.commit((7, 8, 3, 4), (99,), 99)
    assert memory.lookup_topk((8, 9, 3, 4)) == (None, None)
    assert memory.suffix_backoff_conflicts == 1


def test_fallback_disabled_by_default_and_for_ngram_only_memory():
    for enabled, promote in ((0, True), (2, False)):
        memory = CandidateMemory(Automaton(), [1, 2, 3, 4], 4,
            suffix_backoff=enabled, promote_topk=promote, suffix_min_support=1)
        memory.commit((1, 2, 3, 4), (10,), 10)
        assert memory.lookup_topk((8, 9, 3, 4)) == (None, None)


def test_admission_peek_does_not_add_lookup_or_early_update_statistics():
    memory = CandidateMemory(Automaton(), [1, 2, 3], 3)
    overlay = ((memory.context_key((1, 2, 3)), (10,), 5),)
    assert memory.lookup_topk((1, 2, 3), overlay, current_cycle=4, record_lookup=False) == (None, None)
    assert memory.branch_overlay_delayed_skips == 0
    assert memory.lookup_topk((1, 2, 3), overlay, current_cycle=5, record_lookup=False) == ((10,), 'overlay')
    assert memory.branch_overlay_hits == 0 and not memory._precommit_overlay_lookups


def test_logit_only_launch_requires_full_minimum_path_and_keeps_ancestor_gate():
    from loopahead.engine.executor import LoopAheadExecutor
    from loopahead.engine.pipeline import PipelineLane, PipelineSchedule
    memory = CandidateMemory(Automaton(), [1, 2, 3], 3)
    overlay = (((1, 2, 3), (4,), 0), ((2, 3, 4), (5,), 0))
    root = PipelineLane(0, 10, 3, context=(1, 2, 3), q1_tree_logit_overlay=overlay)
    ex = LoopAheadExecutor.__new__(LoopAheadExecutor)
    ex._tree_root_policy = 'birth'
    ex.draft_q1_tree_warmup_tokens = 0
    ex.tree_memory, ex._q1_tree_logit_only_min_path = memory, 3
    ex.metrics = {'pipeline_cycles': 0}
    ex._q1_tree_coverage = dict(logit_only_short=0, logit_only_admitted=0)
    ex.draft_q1_tree_min_history_support = 1
    ex.q1_tree_skipped_no_history = ex.q1_tree_skipped_low_support = 0
    ex._tree_ancestor_policy = 'off'
    ex._q1_tree_yield_gate = NS(should_launch=lambda key: True)
    ex.draft_q1_tree_block_ready_gate = False
    assert ex.should_prefetch_q1_tree(root)
    assert ex._q1_tree_coverage['logit_only_admitted'] == 1
    ex._q1_tree_logit_only_min_path = 4
    assert not ex.should_prefetch_q1_tree(root)
    ex._q1_tree_logit_only_min_path = 3
    ex._tree_ancestor_policy = 'q2_consistent'
    ex._tree_root_evidence = lambda row: dict(agreeing=0, conflicting=1, unknown=0)
    ex._tree_ancestor_counts = dict(checked=0, agreeing_edges=0, conflicting_edges=0,
                                    unknown_edges=0, conflict_skipped=0)
    assert not ex.should_prefetch_q1_tree(root)
    assert ex._tree_ancestor_counts['conflict_skipped'] == 1
    assert root.stage == 0 and root.state is None


def test_local_suffix_uses_longest_then_newest_and_respects_visibility():
    memory = CandidateMemory(Automaton(), [1, 2, 3, 4], 4,
        suffix_backoff=1, suffix_min_support=1, suffix_local=True)
    memory.commit((0, 0, 3, 4), (10,), 10)
    overlay = (((6, 9, 3, 4), (20,), 1), ((7, 8, 0, 4), (30,), 2),
               ((1, 9, 3, 4), (40,), 5))
    before = (list(memory.automaton.inserted), dict(memory._topk_by_context))
    assert memory.lookup_topk((8, 9, 3, 4), overlay, current_cycle=4) == ((20,), 'overlay_backoff')
    assert memory.lookup_topk((8, 9, 3, 4), overlay, current_cycle=5) == ((40,), 'overlay_backoff')
    assert memory.lookup_topk((8, 9, 3, 4), (), current_cycle=5) == ((10,), 'backoff')
    # A different branch's local row is unavailable if it wasn't inherited.
    assert (memory.automaton.inserted, dict(memory._topk_by_context)) == before
    memory.commit((8, 9, 3, 4), (50,), 50)
    assert memory.lookup_topk((8, 9, 3, 4), overlay, current_cycle=5) == ((50,), 'committed')


@pytest.mark.parametrize('allow,promote,online', [(False, True, True), (True, False, True), (True, True, False)])
def test_local_suffix_does_not_bypass_disabled_memory_modes(allow, promote, online):
    memory = CandidateMemory(Automaton(), [1, 2, 3, 4], 4,
        suffix_backoff=1, suffix_local=True, allow_branch_overlay=allow,
        promote_topk=promote, online_updates=online)
    overlay = (((0, 0, 0, 4), (10,), 1),)
    assert memory.lookup_topk((8, 9, 3, 4), overlay, current_cycle=5) == (None, None)


def test_rebuild_restores_native_failure_border_after_prior_retrieval():
    from loopahead.engine.draft_tree import load_automaton
    try:
        automaton = load_automaton()(1000)
    except (ImportError, ModuleNotFoundError):
        pytest.skip('native LOOPAHEAD automaton is not installed')
    memory = CandidateMemory(automaton, [1, 2, 3, 4, 2, 3, 5, 6], 4)
    memory.prepare_history_match((1, 2, 3))
    assert (3, 4) in [tuple(path) for path in automaton.retrieve(3, 8, True).candidates]
    memory.prepare_history_match((1, 2, 3, 5))
    assert automaton.retrieve(5, 8, True).candidates == [[5]]
    memory.prepare_history_match((1, 2, 3, 5), rebuild_links=True)
    assert (5, 6) in [tuple(path) for path in automaton.retrieve(5, 8, True).candidates]
    assert memory.history_rebuilds == 1


def test_tail_matching_only_limits_automaton_scan_not_context_key():
    class Matcher(Automaton):
        def reset_to_root(self):
            pass
        def trans_tokens(self, tokens):
            self.scanned = tuple(tokens)
    memory = CandidateMemory(Matcher(), list(range(20)), 4, history_span=8)
    context = tuple(range(100))
    key = memory.context_key(context)
    memory.prepare_history_match(context, tail_match=True)
    assert memory.automaton.scanned == context[-8:-1]
    assert memory.context_key(context) == key and len(context) == 100
    assert memory.history_scanned_tokens == 7 and memory.history_tail_saved_tokens == 92


def test_anchored_history_restores_nonleaf_suffix_without_rebuilding_or_logits():
    from loopahead.engine.draft_tree import load_automaton
    from loopahead.engine.history_anchor import AnchoredQ1HistoryMemory
    try:
        automaton = load_automaton()(1000)
    except (ImportError, ModuleNotFoundError):
        pytest.skip('native LOOPAHEAD automaton is not installed')
    memory = AnchoredQ1HistoryMemory(automaton, [1, 2, 3, 4, 2, 3, 5, 6], 4)
    memory.retrieve_history((1, 2, 3), 8, True)
    candidate = memory.retrieve_history((1, 2, 3, 5), 8, True)
    assert (5, 6) in [tuple(path) for path in candidate.candidates]
    assert memory.history_anchor_hits == 2 and memory.history_rebuilds == 0
    assert (2, 3, 5) in memory._history_prefixes and (2, 3, 5, 6) not in memory._history_prefixes


def test_anchor_index_only_learns_final_history_and_is_bounded():
    from loopahead.engine.history_anchor import AnchoredQ1HistoryMemory
    memory = AnchoredQ1HistoryMemory(Automaton(), [1, 2, 3, 4], 4)
    before = dict(memory._history_prefixes)
    memory.stage_path((4, 9), ((9,), (10,)))
    assert dict(memory._history_prefixes) == before
    memory.commit((1, 2, 3, 4), (9,), 10)
    assert (2, 3, 4) in memory._history_prefixes
    assert (4, 9) not in memory._history_prefixes
    memory.max_context_rows = 2
    for token in range(11, 20):
        memory.commit(memory.committed_tokens, (), token)
    assert len(memory._history_prefixes) <= 2
