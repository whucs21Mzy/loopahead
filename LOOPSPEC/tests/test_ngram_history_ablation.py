"""Historical-token ablation must not remove contextual early-q1 evidence."""
from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.echo_tree import (
    EchoQ1Tree, EchoQ1TwoTierMemory, load_echo_automaton,
    parse_ngram_history_flag, refill_tree_with_context_logits,
)
from sglang_recurrent.loopspec.history_anchor import AnchoredQ1HistoryMemory


class Automaton:
    def __init__(self):
        self.inserted = []
        self.builds = 0
        self.retrievals = 0
        self.scans = []
        self.resets = 0

    def insert(self, tokens):
        self.inserted.append(tuple(tokens))

    def build(self):
        self.builds += 1

    def reset_to_root(self):
        self.resets += 1

    def trans_tokens(self, tokens):
        self.scans.append(tuple(tokens))

    def retrieve(self, root, budget, is_chain):
        self.retrievals += 1
        return NS(candidates=[[root, root + 1]], tree_candidates=[root, root + 1],
            position_ids=[0, 1], attn_mask=[[1, 0], [1, 1]], retrieve_indices=[[0, 1]])


@pytest.mark.parametrize('memory_type', [EchoQ1TwoTierMemory, AnchoredQ1HistoryMemory])
def test_off_neither_seeds_commits_scans_nor_retrieves_historical_tokens(memory_type):
    auto = Automaton()
    memory = memory_type(auto, list(range(12)), 4, history_span=8, history_enabled=False)
    assert memory.committed_tokens == list(range(12))
    assert auto.builds == 1  # preserve setup; no hot-path historical work
    assert auto.inserted == [] and not memory.verified_contexts
    memory.commit(tuple(range(12)), (12, 13), 12, cycle=4)
    assert memory.committed_tokens == list(range(13))
    assert memory.lookup_topk(tuple(range(12))) == ((12, 13), 'committed')
    assert memory.promoted_topk_rows == 1
    memory.prepare_history_match(tuple(range(13)), rebuild_links=True, tail_match=True)
    buffer = memory.retrieve_history(tuple(range(13)), 8, True,
        rebuild_links=True, tail_match=True)
    tree = EchoQ1Tree.from_buffer(buffer, 12)
    assert tree.tokens == (12,) and tree.depths == (0,) and tree.paths == ((0,),)
    assert auto.builds == 1 and not auto.scans and auto.resets == auto.retrievals == 0
    assert auto.inserted == [] and memory.history_support((9, 10, 11)) == 0
    assert memory.history_seed_patterns == memory.history_commit_patterns == 0
    assert memory.history_retrieval_calls == memory.history_rebuilds == 0
    assert memory.history_scanned_tokens == 0 and memory.history_disabled_root_fallbacks == 1
    assert not getattr(memory, '_history_prefixes', {})


def test_default_on_preserves_both_short_and_long_history_windows():
    auto = Automaton()
    seed = list(range(8))
    memory = EchoQ1TwoTierMemory(auto, seed, 4, history_span=8)
    expected = [tuple(seed[i:i + 4]) for i in range(5)] + [tuple(seed)]
    assert memory.history_enabled and auto.inserted == expected
    assert memory.history_seed_patterns == 6 and memory.history_support((0, 1, 2)) == 1
    memory.commit(seed, (8, 9), 8)
    assert auto.inserted[-2:] == [tuple(range(5, 9)), tuple(range(1, 9))]
    assert memory.history_commit_patterns == 2
    assert memory.history_support((5, 6, 7)) == 1
    memory.retrieve_history((5, 6, 7), 8, True)
    assert memory.history_retrieval_calls == auto.retrievals == 1


@pytest.mark.parametrize('history_enabled', [True, False])
def test_context_keys_overlay_visibility_and_q1_suffix_fallback_are_not_ablated(history_enabled):
    memory = EchoQ1TwoTierMemory(Automaton(), [1, 2, 3, 4], 4,
        history_enabled=history_enabled, suffix_backoff=2, suffix_min_support=2)
    memory.commit((1, 2, 3, 4), (10, 11), 10)
    memory.commit((5, 6, 3, 4), (10, 12), 10)
    assert memory.context_key((0, 8, 9, 3, 4)) == (8, 9, 3, 4)
    assert memory.lookup_topk((8, 9, 3, 4)) == ((10, 12), 'backoff')
    overlay = (((8, 9, 3, 4), (20, 21), 5),)
    assert memory.lookup_topk((8, 9, 3, 4), overlay, current_cycle=4) == ((10, 12), 'backoff')
    assert memory.lookup_topk((8, 9, 3, 4), overlay, current_cycle=5) == ((20, 21), 'overlay')
    assert memory.lookup_topk((1, 2, 3, 4)) == ((10, 11), 'committed')


@pytest.mark.parametrize('budget', [1, 2, 4, 8, 16])
def test_q1_only_refill_keeps_graph_budget_depth_and_causal_ancestors(budget):
    memory = EchoQ1TwoTierMemory(Automaton(), [1, 2, 3, 4], 4, history_enabled=False)
    context = (1, 2, 3, 4)
    overlay = tuple((memory.context_key(context + tuple(range(5, token + 1))),
        (token + 1, 99), 0) for token in range(4, 10))
    buffer = memory.retrieve_history(context, budget, True)
    filled, _ = refill_tree_with_context_logits(buffer, root_token=4, context=context,
        memory=memory, branch_overlay=overlay, current_cycle=0, max_nodes=budget,
        breadth=2, spine_first=True, max_depth=6, spine_reserve_nodes=0, q1_priority=True)
    tree = EchoQ1Tree.from_buffer(filled, 4)
    assert 1 <= tree.node_count <= budget and max(tree.depths) < 6
    assert all(source != 'history' for source in tree.sources[1:])
    if budget >= 8:
        assert [4, 5, 6, 7, 8, 9] in filled.candidates
    assert memory.automaton.inserted == []


def test_full_prefix_computed_rows_and_final_rejection_still_apply_without_history():
    memory = EchoQ1TwoTierMemory(Automaton(), [1, 2, 3], 3,
        history_enabled=False, computed_logits_mode='available')
    cache = memory.computed_logits
    assert cache.publish((1, 2, 3, 4), (5, 6), input_index=2, position=3,
        source='bonus', available_cycle=5)
    assert memory.lookup_topk((1, 2, 3, 4), current_cycle=4) == (None, None)
    assert memory.lookup_topk((1, 2, 3, 4), current_cycle=5) == ((5, 6), 'computed')
    assert memory.lookup_topk((9, 2, 3, 4), current_cycle=5) == (None, None)
    memory.commit((1, 2, 3), (4,), 99, cycle=5)
    assert not cache.rows and memory.automaton.inserted == []


def test_future_q1_rows_keep_visibility_and_authoritative_prefix_pruning():
    memory = EchoQ1TwoTierMemory(Automaton(), [1, 2, 3], 3,
        history_enabled=False, future_logits_mode='all')
    memory.future_logits.stage((1, 2, 3), EchoQ1Tree.from_chain((3, 4, 5)),
        ((4,), (5,), (6,)), (0, 1), available_cycle=2, bonus_token=5)
    assert memory.lookup_topk((1, 2, 3, 4), current_cycle=1) == (None, None)
    assert memory.lookup_topk((1, 2, 3, 4), current_cycle=2) == ((5,), 'future')
    memory.commit((1, 2, 3), (4,), 99, cycle=2)
    assert not memory.future_logits.rows and memory.automaton.inserted == []


def test_history_free_tree_admission_still_uses_q1_path_and_ancestor_gates():
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    from sglang_recurrent.loopspec.pipeline import PipelineLane
    memory = EchoQ1TwoTierMemory(Automaton(), [1, 2, 3], 3, history_enabled=False)
    root = PipelineLane(0, 10, 3, context=(1, 2, 3),
        q1_tree_logit_overlay=(((1, 2, 3), (4,), 0), ((2, 3, 4), (5,), 0)))
    ex = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
    ex._tree_root_policy = 'birth'
    ex.echo_q1_tree_warmup_tokens = 0
    ex.tree_memory, ex._q1_tree_logit_only_min_path = memory, 3
    ex.metrics = {'pipeline_cycles': 0}
    ex._q1_tree_coverage = dict(logit_only_short=0, logit_only_admitted=0)
    ex.echo_q1_tree_min_history_support = 1
    ex.q1_tree_skipped_no_history = ex.q1_tree_skipped_low_support = 0
    ex._tree_ancestor_policy = 'off'
    ex._q1_tree_yield_gate = NS(should_launch=lambda key: True)
    ex.echo_q1_tree_block_ready_gate = False
    assert ex.should_prefetch_q1_tree(root)
    ex._q1_tree_logit_only_min_path = 4
    assert not ex.should_prefetch_q1_tree(root)
    ex._q1_tree_logit_only_min_path = 3
    ex._tree_ancestor_policy = 'q2_consistent'
    ex._tree_root_evidence = lambda row: dict(agreeing=0, conflicting=1, unknown=0)
    ex._tree_ancestor_counts = dict(checked=0, agreeing_edges=0, conflicting_edges=0,
        unknown_edges=0, conflict_skipped=0)
    assert not ex.should_prefetch_q1_tree(root)
    assert root.stage == 0 and root.state is None


def test_native_automaton_can_be_left_empty_with_no_retrieval():
    try:
        native = load_echo_automaton()(1000)
    except (ImportError, ModuleNotFoundError):
        pytest.skip('native ECHO automaton is not installed')
    memory = EchoQ1TwoTierMemory(native, list(range(20)), 4,
        history_span=8, history_enabled=False)
    memory.commit(tuple(range(20)), (20,), 20)
    tree = EchoQ1Tree.from_buffer(memory.retrieve_history((18, 19, 20), 8, True), 20)
    assert tree.tokens == (20,) and memory.history_retrieval_calls == 0


@pytest.mark.parametrize('value', ['', 'off', 'false', '2'])
def test_invalid_history_switch_fails_closed(value):
    with pytest.raises(ValueError, match='must be 0 or 1'):
        parse_ngram_history_flag(value)


def test_history_switch_defaults_are_explicit_boolean():
    assert parse_ngram_history_flag('1') is True
    assert parse_ngram_history_flag('0') is False
    with pytest.raises(ValueError, match='must be boolean'):
        EchoQ1TwoTierMemory(Automaton(), [1, 2, 3], 3, history_enabled='0')
