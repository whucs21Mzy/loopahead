from types import SimpleNamespace as NS
import pytest

from sglang_recurrent.loopspec.echo_tree import (
    EchoQ1Tree, EchoQ1TwoTierMemory, refill_tree_with_context_logits)
from sglang_recurrent.loopspec.q1_future import FutureQ1Logits


class Automaton:
    def __init__(self):
        self.inserted = []
    def insert(self, tokens):
        self.inserted.append(tuple(tokens))
    def build(self):
        pass


def test_tail_readout_is_not_the_bonus_input_readout():
    cache = FutureQ1Logits()
    tree = EchoQ1Tree.from_chain((3, 4, 5, 6))
    cache.stage((1, 2, 3), tree, ((4,), (5,), (6,), (7,)), (0, 1),
                available_cycle=3, bonus_token=5)
    assert cache.lookup((1, 2, 3, 4), cycle=3) == (5,)
    assert cache.lookup((1, 2, 3, 4, 5), cycle=3) == (6,)
    assert cache.bonus_present == 1 and cache.offpath_hits == 1
    cache = FutureQ1Logits()
    cache.stage((1, 2, 3), tree, ((4,), (5,), (), ()), (0, 1),
                available_cycle=3, bonus_token=5)
    assert cache.lookup((1, 2, 3, 4, 5), cycle=3) is None
    assert cache.bonus_missing == 1


def test_exact_full_prefix_timing_and_nonmutating_peek():
    cache = FutureQ1Logits()
    tree = EchoQ1Tree.from_chain((3, 4, 5))
    cache.stage((1, 2, 3), tree, ((4,), (5,), (6,)), (0, 1),
                available_cycle=4, bonus_token=5)
    assert cache.lookup((1, 2, 3, 4, 5), cycle=3, record=False) is None
    assert cache.delayed == cache.hits == 0
    assert cache.lookup((9, 2, 3, 4, 5), cycle=4) is None
    assert cache.lookup((1, 2, 3, 4, 5), cycle=4, record=False) == (6,)
    assert cache.hits == 0
    cache.prune((1, 2, 3, 8))
    assert not cache.rows and cache.pruned == 3


def test_future_rows_are_bounded_and_final_commit_drops_consumed_rows():
    cache = FutureQ1Logits(2)
    tree = EchoQ1Tree.from_chain((3, 4, 5))
    cache.stage((1, 2, 3), tree, ((4,), (5,), (6,)), (0, 1, 2),
                available_cycle=1, bonus_token=6)
    assert len(cache.rows) == 2 and cache.evicted == 1
    cache.prune((1, 2, 3, 4, 5))
    assert list(cache.rows) == [(1, 2, 3, 4, 5)]


@pytest.mark.parametrize('online,promote,overlay', [(False, True, True), (True, False, True), (True, True, False)])
def test_future_cache_respects_disabled_memory_modes(online, promote, overlay):
    memory = EchoQ1TwoTierMemory(Automaton(), [1, 2, 3], 3,
        future_logits_mode='all', online_updates=online, promote_topk=promote,
        allow_branch_overlay=overlay)
    assert memory.future_logits is None


def test_future_logits_extend_bonus_chain_before_lane_birth_without_promoting_history():
    memory = EchoQ1TwoTierMemory(Automaton(), [1, 2, 3], 3, future_logits_mode='all')
    tree = EchoQ1Tree.from_chain((3, 4, 5, 6))
    memory.future_logits.stage((1, 2, 3), tree, ((4,), (5,), (6,), (7,)), (0, 1),
        available_cycle=2, bonus_token=5)
    before = list(memory.automaton.inserted)
    assert memory.lookup_topk((1, 2, 3, 4, 5), current_cycle=2) == ((6,), 'future')
    rebuilt, _ = refill_tree_with_context_logits(NS(candidates=[[5]]), root_token=5,
        context=(1, 2, 3, 4, 5), memory=memory, branch_overlay=(), current_cycle=2,
        max_nodes=4, breadth=1, spine_first=True, max_depth=4, spine_reserve_nodes=0)
    assert rebuilt.candidates == [[5, 6, 7]]
    assert memory.automaton.inserted == before and not memory._topk_by_context
    assert memory.promoted_topk_rows == 0
    memory.commit((1, 2, 3), (4,), 4)
    assert memory.lookup_topk((1, 2, 3, 4, 5), current_cycle=2) == ((6,), 'future')
    memory.commit((1, 2, 3, 4), (99,), 99)
    assert memory.lookup_topk((1, 2, 3, 4, 5), current_cycle=2) == (None, None)


@pytest.mark.parametrize('prompt_length,ngram', [(2, 3), (10, 3), (55, 10), (92, 10), (101, 10)])
@pytest.mark.parametrize('full_context', [False, True])
def test_future_commit_preserves_matching_unconsumed_rows_with_long_prompt(prompt_length, ngram, full_context):
    prompt = tuple(range(100, 100 + prompt_length))
    seed = (*prompt, 500)
    context = seed if full_context else (*prompt[-(ngram - 1):], 500)
    memory = EchoQ1TwoTierMemory(Automaton(), seed, ngram, future_logits_mode='all')
    future = memory.future_logits
    future.stage(context, EchoQ1Tree.from_chain((500, 501, 502, 503)),
                 ((501,), (502,), (503,), (504,)), (0, 1),
                 available_cycle=4, bonus_token=502)
    memory.commit(context, (501,), 501, cycle=2)
    memory.commit(context + (501,), (502,), 502, cycle=3)
    assert tuple(memory.committed_tokens) == seed + (501, 502)
    # Keep all generated context, not only the last n-gram or token.
    wanted = context + (501, 502)
    assert memory.lookup_topk(wanted, current_cycle=3, record_lookup=False) == (None, None)
    assert memory.lookup_topk(wanted, current_cycle=4) == ((503,), 'future')
    assert memory.lookup_topk((999,) + wanted[1:], current_cycle=4) == (None, None)
    assert future.pruned == 2 and len(future.rows) == 2
    # Final rejection removes the incompatible suffix, including computed offpath rows.
    memory.commit(wanted, (503,), 777, cycle=4)
    assert not future.rows and future.pruned == 4


@pytest.mark.parametrize('bad_context', [(), (999, 18, 19, 20), tuple(range(9, 21))])
def test_invalid_future_commit_is_rejected_before_any_history_or_cache_mutation(bad_context):
    memory = EchoQ1TwoTierMemory(Automaton(), tuple(range(10, 21)), 3, future_logits_mode='all')
    memory.future_logits.stage((18, 19, 20), EchoQ1Tree.from_chain((20, 21)),
        ((21,), (22,)), (0,), available_cycle=1, bonus_token=21)
    before = (list(memory.committed_tokens), list(memory.automaton.inserted),
              dict(memory.future_logits.rows), memory.future_logits.pruned)
    with pytest.raises(ValueError, match='committed context'):
        memory.commit(bad_context, (21,), 21)
    assert before == (memory.committed_tokens, memory.automaton.inserted,
                      dict(memory.future_logits.rows), memory.future_logits.pruned)


def test_future_commit_cannot_change_retained_context_origin_between_tokens():
    memory = EchoQ1TwoTierMemory(Automaton(), tuple(range(10, 21)), 3, future_logits_mode='all')
    memory.commit((18, 19, 20), (21,), 21)
    before = list(memory.committed_tokens)
    with pytest.raises(ValueError, match='context origin'):
        memory.commit((19, 20, 21), (22,), 22)
    assert memory.committed_tokens == before
