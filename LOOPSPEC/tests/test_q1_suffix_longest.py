from types import SimpleNamespace as NS
import pytest
from sglang_recurrent.loopspec.echo_tree import EchoQ1TwoTierMemory


def memory(*, longest=True, support=1, **kwargs):
    return EchoQ1TwoTierMemory(NS(insert=lambda window: None, build=lambda: None), (), 4,
        suffix_backoff=1, suffix_min_support=support, suffix_longest=longest, **kwargs)


def test_longer_context_survives_conflicting_recent_single_token():
    for longest, expected in ((True, (10,11)), (False, (20,21))):
        m = memory(longest=longest)
        m.commit((1,2,3,4), (10,11), 10)
        m.commit((5,6,7,4), (20,21), 20)
        assert m.lookup_topk((9,2,3,4)) == (expected, 'backoff')
        assert m.suffix_longest_hits == int(longest)
        assert m.suffix_match_tokens == (3 if longest else 1)
        assert (9,2,3,4) not in m._topk_by_context


def test_exact_and_visible_branch_rows_still_take_precedence():
    m = memory()
    m.commit((1,2,3,4), (10,11), 10)
    m.commit((5,6,7,4), (20,21), 20)
    assert m.lookup_topk((1,2,3,4)) == ((10,11), 'committed')
    overlay = (((9,2,3,4),(30,31),10),)
    assert m.lookup_topk((9,2,3,4),overlay,current_cycle=9) == ((10,11),'backoff')
    assert m.lookup_topk((9,2,3,4),overlay,current_cycle=10) == ((30,31),'overlay')


def test_longest_conflict_cannot_be_bypassed_with_shorter_supported_key():
    m = memory(support=2)
    m.commit((1,2,3,4),(10,),10)
    m.commit((5,6,7,4),(20,),20)
    m.commit((6,6,7,4),(20,),20)
    assert m._suffix_rows[(4,)][1] == 2
    assert m.lookup_topk((9,2,3,4)) == (None,None)
    assert m.lookup_topk((9,6,7,4)) == ((20,),'backoff')


def test_longest_deduplicates_context_writes_and_respects_memory_bound():
    m = memory(support=2)
    m.commit((1,2,3,4),(10,),10)
    m.commit((1,2,3,4),(10,),10)
    assert m._suffix_rows[(2,3,4)][1] == 1
    m.commit((9,2,3,4),(10,),10)
    assert m.lookup_topk((8,2,3,4), record_lookup=False) == ((10,),'backoff')
    assert m.suffix_longest_hits == 0
    m.max_context_rows = 2
    m.commit((4,5,6,7),(20,),20)
    assert len(m._suffix_rows) == 2


def test_ngram_only_does_not_invent_q1_fallback_rows():
    for kwargs in ({'online_updates':False},{'promote_topk':False}):
        m = memory(**kwargs)
        m.commit((1,2,3,4),(10,),10)
        assert not m._suffix_rows
        assert m.lookup_topk((9,2,3,4)) == (None,None)


def test_suffix_mixture_preserves_primary_top1_and_exact_rows():
    m = memory(suffix_mix=True)
    m.commit((1,2,3,4),(10,11,12,13),10)
    m.commit((5,6,7,4),(20,21,22,23),20)
    assert m.lookup_topk((9,2,3,4)) == ((10,20,11,12),'backoff')
    assert m.suffix_mixed_hits == 1
    assert m.lookup_topk((1,2,3,4)) == ((10,11,12,13),'committed')
    assert m.lookup_topk((9,2,3,4),(((9,2,3,4),(30,31)),)) == ((30,31),'overlay')
    assert (9,2,3,4) not in m._topk_by_context


def test_suffix_mixture_deduplicates_and_does_not_bypass_support():
    m = memory(suffix_mix=True)
    m.commit((1,2,3,4),(10,11),10)
    m.commit((5,6,7,4),(10,12),10)
    assert m.lookup_topk((9,2,3,4)) == ((10,11),'backoff')
    assert m.suffix_mixed_hits == 0
    with pytest.raises(ValueError, match='longest'):
        memory(longest=False, suffix_mix=True)
