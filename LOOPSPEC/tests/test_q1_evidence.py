import copy
import pickle
from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.echo_tree import EchoQ1TwoTierMemory
from sglang_recurrent.loopspec.q1_evidence import Q1ContextRow


def memory(**kwargs):
    return EchoQ1TwoTierMemory(NS(insert=lambda x: None, build=lambda: None), (), 4,
        suffix_backoff=1, suffix_min_support=1, suffix_longest=True,
        track_context_origins=True, **kwargs)


def test_overlay_context_is_backwards_compatible_immutable_and_copyable():
    entry = Q1ContextRow((2,3,4,5), (6,7), 8, (1,2,3,4,5))
    assert entry == ((2,3,4,5), (6,7), 8) and len(entry) == 3
    for copied in (copy.copy(entry), copy.deepcopy(entry), pickle.loads(pickle.dumps(entry))):
        assert copied == entry and copied.context == (1,2,3,4,5)
    with pytest.raises(AttributeError):
        entry._context = (9,)


def test_exact_origins_and_bounded_key_hits_are_distinct():
    m = memory()
    m.commit((1,2,3,4,5), (6,7), 6)
    for ctx, scope, matched in [((1,2,3,4,5), 'full_context', 5),
            ((9,2,3,4,5), 'context_key', 4), ((2,3,4,5), 'context_key', 4)]:
        found = m.lookup_topk_evidence(ctx, record_lookup=False)
        assert (found.row, found.source, found.scope, found.matched_tokens) == (
            (6,7), 'committed', scope, matched)
    assert m.context_cache_hits == 0


def test_overlay_origin_visibility_and_lexical_backoff():
    m = memory(suffix_local=True)
    entry = Q1ContextRow((2,3,4,5), (6,7), 8, (1,2,3,4,5))
    assert m.lookup_topk_evidence(entry.context, (entry,), current_cycle=7).row is None
    a = m.lookup_topk_evidence(entry.context, (entry,), current_cycle=8)
    assert (a.scope, a.matched_tokens) == ('full_context', 5)
    b = m.lookup_topk_evidence((9,2,3,4,5), (entry,), current_cycle=8)
    assert (b.scope, b.matched_tokens) == ('context_key', 4)
    c = m.lookup_topk_evidence((9,8,7,6,5), (entry,), current_cycle=8)
    assert (c.source, c.kind, c.matched_tokens) == ('overlay_backoff', 'suffix_one', 1)
    legacy = m.lookup_topk_evidence(entry.context, (tuple(entry),), current_cycle=8)
    assert legacy.scope == 'context_key'


@pytest.mark.parametrize('cross_tier', [False, True])
def test_actual_suffix_span_is_returned_without_duplicate_lookup(cross_tier):
    m = memory(suffix_cross_tier=cross_tier)
    m.commit((1,2,3,4), (10,11), 10)
    m.commit((5,6,7,4), (20,21), 20)
    a = m.lookup_topk_evidence((9,2,3,4))
    b = m.lookup_topk_evidence((9,9,9,4))
    assert (a.row, a.kind, a.matched_tokens) == ((10,11), 'suffix_long', 3)
    assert (b.row, b.kind, b.matched_tokens) == ((20,21), 'suffix_one', 1)
    assert m.suffix_backoff_hits == 2 and m.suffix_match_tokens == 4
    assert m.lookup_topk((9,2,3,4), record_lookup=False) == (a.row, a.source)


def test_committed_origin_cache_is_bounded_with_rows():
    m = memory()
    m.max_context_rows = 2
    for t in range(4):
        m.commit((t,2,3,t), (10,), 10)
    assert len(m._topk_context_origins) == len(m._topk_by_context) == 2
    m.commit((9,3,2,3,3), (11,), 11)
    assert m.lookup_topk_evidence((3,2,3,3)).scope == 'context_key'
    assert m.lookup_topk_evidence((9,3,2,3,3)).scope == 'full_context'


def test_disabled_provenance_does_not_claim_short_key_is_complete_context():
    m = EchoQ1TwoTierMemory(NS(insert=lambda x: None, build=lambda: None), (), 4)
    m.commit((9,1,2,3,4), (10,), 10)
    assert m._topk_context_origins is None
    assert m.lookup_topk_evidence((1,2,3,4)).scope == 'context_key'
