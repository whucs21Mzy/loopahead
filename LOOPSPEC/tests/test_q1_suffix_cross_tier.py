from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.echo_tree import EchoQ1TwoTierMemory


def memory(**kwargs):
    return EchoQ1TwoTierMemory(NS(insert=lambda tokens: None, build=lambda: None), (), 4,
        suffix_backoff=1, suffix_longest=True, suffix_local=True,
        suffix_cross_tier=True, **kwargs)


def test_longer_committed_context_beats_shorter_fresh_alias():
    m = memory(suffix_min_support=1)
    m.commit((1, 2, 3, 4), (10, 11), 10)
    overlay = (((7, 8, 9, 4), (20, 21), 1),)
    before = dict(m._topk_by_context)
    assert m.lookup_topk((9, 2, 3, 4), overlay, current_cycle=2) == ((10, 11), 'backoff')
    assert m.suffix_cross_tier_committed_wins == 1
    assert m.suffix_local_hits == 0 and m._topk_by_context == before


def test_equal_specificity_prefers_early_visible_branch_row():
    m = memory(suffix_min_support=1)
    m.commit((1, 2, 3, 4), (10,), 10)
    overlay = (((5, 2, 3, 4), (20,), 3), ((6, 2, 3, 4), (30,), 5))
    assert m.lookup_topk((9, 2, 3, 4), overlay, current_cycle=4) == ((20,), 'overlay_backoff')
    assert m.lookup_topk((9, 2, 3, 4), overlay, current_cycle=5) == ((30,), 'overlay_backoff')
    assert m.suffix_cross_tier_local_wins == 2


def test_longer_early_context_beats_shorter_committed_match():
    m = memory(suffix_min_support=1)
    m.commit((1, 7, 8, 4), (10,), 10)
    assert m.lookup_topk((9, 2, 3, 4), (((5, 2, 3, 4), (20,), 0),)) == ((20,), 'overlay_backoff')


def test_exact_rows_and_delay_are_not_bypassed():
    m = memory(suffix_min_support=1)
    m.commit((1, 2, 3, 4), (10,), 10)
    overlay = (((5, 2, 3, 4), (20,), 3),)
    assert m.lookup_topk((1, 2, 3, 4), overlay, current_cycle=4) == ((10,), 'committed')
    assert m.lookup_topk((5, 2, 3, 4), overlay, current_cycle=4) == ((20,), 'overlay')
    assert m.lookup_topk((5, 2, 3, 4), overlay, current_cycle=2) == ((10,), 'backoff')


def test_unresolved_longer_context_blocks_weak_alias_but_not_equal_early_match():
    m = memory(suffix_min_support=2)
    m.commit((1, 2, 3, 4), (10,), 10)
    assert m.lookup_topk((9, 2, 3, 4), (((5, 6, 7, 4), (20,), 0),)) == (None, None)
    assert m.suffix_cross_tier_blocked == 1
    assert m.lookup_topk((9, 2, 3, 4), (((5, 2, 3, 4), (20,), 0),)) == ((20,), 'overlay_backoff')


def test_admission_peek_does_not_publish_or_count_hits():
    m = memory(suffix_min_support=1)
    m.commit((1, 2, 3, 4), (10,), 10)
    assert m.lookup_topk((9, 2, 3, 4), (((5, 6, 7, 4), (20,), 0),), record_lookup=False) == ((10,), 'backoff')
    assert not m.suffix_backoff_hits and not m.suffix_cross_tier_committed_wins
    assert not m.branch_overlay_hits and not m._precommit_overlay_lookups


@pytest.mark.parametrize('flags', [dict(online_updates=False), dict(promote_topk=False)])
def test_disabled_updates_cannot_create_early_alias(flags):
    m = memory(**flags)
    m.commit((1, 2, 3, 4), (10,), 10)
    assert m.lookup_topk((9, 2, 3, 4), (((5, 2, 3, 4), (20,), 0),)) == (None, None)


def test_cross_tier_requires_suffix_index():
    with pytest.raises(ValueError, match='longest-suffix'):
        EchoQ1TwoTierMemory(NS(insert=lambda tokens: None, build=lambda: None), (), 4,
            suffix_cross_tier=True)
