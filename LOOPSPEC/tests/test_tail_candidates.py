"""CPU-only tests: bounded suffix proposals cannot grant verification authority."""

import pytest

from sglang_recurrent.loopspec.tail_candidates import TailCandidateIndex


def index(tokens=(), **kwargs):
    return TailCandidateIndex(tokens, ngram=10, max_suffix=3, **kwargs)


def test_history_uses_short_suffix_of_actual_root_and_causal_chain_metadata():
    memory = index((99, 10, 11, 12, 13, 14))
    result = memory.candidate((77, 88, 10, 11), cycle=0)
    assert result.tokens == (11, 12, 13, 14)
    assert result.accepted and result.sources == ('root',) + ('history',) * 3
    assert result.suffix_lengths == (0, 2, 3, 3)
    assert result.buffer.candidates == [[11, 12, 13, 14]]
    assert result.buffer.retrieve_indices == [[0, 1, 2, 3]]
    assert result.buffer.attn_mask == [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]]
    assert memory.committed_tokens == [99, 10, 11, 12, 13, 14]


def test_final_append_activates_history_but_candidate_does_not_publish_it():
    memory = index((10, 11))
    before = memory.candidate((99, 10, 11), cycle=0)
    assert before.tokens == (11,) and not before.accepted
    memory.append(12, context=(10, 11))
    memory.append(13, context=(10, 11, 12))
    after = memory.candidate((99, 10, 11), cycle=1)
    assert after.tokens == (11, 12, 13) and after.accepted
    snapshot = memory.observed_transitions, tuple(memory.committed_tokens)
    memory.candidate((98, 10, 11), cycle=2)
    assert snapshot == (memory.observed_transitions, tuple(memory.committed_tokens))
    with pytest.raises(ValueError, match='exact committed context'):
        memory.append(50, context=(10, 11, 50))


def test_retained_lane_context_can_omit_early_prompt_but_must_match_entire_suffix():
    prompt = tuple(range(100, 130))
    memory = index(prompt)
    retained = prompt[-9:]
    memory.append(130, context=retained)
    memory.append(131, context=retained + (130,))
    assert memory.committed_tokens == list(prompt) + [130, 131]
    before = (tuple(memory.committed_tokens), memory.observed_transitions,
              tuple((key, dict(row.counts), row.total) for key, row in memory._rows.items()))
    for invalid in ((), (999,) + retained[1:] + (130, 131),
                    (999,) + tuple(memory.committed_tokens)):
        with pytest.raises(ValueError, match='exact committed context suffix'):
            memory.append(132, context=invalid)
        assert before == (tuple(memory.committed_tokens), memory.observed_transitions,
                          tuple((key, dict(row.counts), row.total) for key, row in memory._rows.items()))


def test_minimum_support_is_real_observation_count():
    memory = index((10, 11, 12, 13), min_support=2)
    assert not memory.candidate((99, 10, 11), cycle=0).accepted
    for token in (77, 10, 11, 12, 13):
        memory.append(token)
    result = memory.candidate((99, 10, 11), cycle=0)
    assert result.tokens[:3] == (11, 12, 13)
    assert result.supports[1:3] == (2, 2)


def test_ambiguous_history_is_rejected_instead_of_tie_breaking():
    memory = index((10, 11, 12, 77, 10, 11, 88))
    result = memory.candidate((99, 10, 11), cycle=0)
    assert result.tokens == (11,)
    assert result.statistics['history_ambiguous'] == 1


def test_longest_ambiguous_suffix_cannot_be_bypassed_by_shorter_majority():
    memory = index((1, 10, 11, 12, 1, 10, 11, 13, 2, 10, 11, 12, 3, 10, 11, 12),
                   min_confidence=0.7)
    assert memory.candidate((99, 1, 10, 11), cycle=0).tokens == (11,)
    assert memory.candidate((99, 4, 10, 11), cycle=0).tokens[:2] == (11, 12)


def test_q1_uses_only_visible_supplied_branch_rows_and_does_not_persist_them():
    overlay = (((1, 10, 11), (12, 90), 2), ((10, 11, 12), (13, 91), 3))
    memory = index()
    early = memory.candidate((99, 10, 11), overlay, cycle=2, source='q1_local')
    assert early.tokens == (11, 12) and not early.accepted
    assert early.statistics['q1_delayed_rows'] == 1
    late = memory.candidate((99, 10, 11), overlay, cycle=3, source='q1_local')
    assert late.tokens == (11, 12, 13) and late.accepted
    assert late.buffer.node_sources == ['history', 'branch_overlay', 'branch_overlay']
    assert late.sources == ('root', 'q1_local', 'q1_local')
    other_branch = memory.candidate((99, 10, 11), (), cycle=3, source='q1_local')
    assert other_branch.tokens == (11,)
    assert memory.context_count == 0 and memory.committed_tokens == []


def test_duplicate_overlay_rows_do_not_fabricate_support():
    same = ((1, 10, 11), (12,), 0)
    memory = index(min_support=2)
    result = memory.candidate((99, 10, 11), (same,) * 8, cycle=0, source='q1_local')
    assert result.tokens == (11,) and result.statistics['q1_visible_rows'] == 1
    result = memory.candidate((99, 10, 11), (same, ((2, 10, 11), (12,), 0)),
                              cycle=0, source='q1_local')
    assert result.tokens == (11, 12) and result.supports[-1] == 2


def test_delayed_newer_row_does_not_hide_old_visible_row():
    memory = index()
    overlay = (((1, 10, 11), (12,), 0), ((1, 10, 11), (88,), 10))
    result = memory.candidate((99, 10, 11), overlay, cycle=3, source='q1_local')
    assert result.tokens == (11, 12)
    result = memory.candidate((99, 10, 11), overlay, cycle=10, source='q1_local')
    assert result.tokens == (11, 88)


def test_q1_conflict_is_rejected_and_hybrid_uses_history_evidence():
    memory = index((10, 11, 12, 13))
    overlay = (((1, 10, 11), (55,), 0), ((2, 10, 11), (66,), 0))
    local = memory.candidate((99, 10, 11), overlay, cycle=0, source='q1_local')
    assert local.tokens == (11,) and local.statistics['q1_ambiguous'] == 1
    hybrid = memory.candidate((99, 10, 11), overlay, cycle=0, source='hybrid')
    assert hybrid.tokens == (11, 12, 13)
    assert hybrid.sources == ('root', 'history', 'history')


def test_hybrid_can_stitch_q1_and_history_but_remains_only_a_proposal():
    memory = index((77, 11, 12, 13, 14))
    overlay = (((1, 10, 11), (12,), 0),)
    result = memory.candidate((99, 10, 11), overlay, cycle=0, source='hybrid')
    assert result.tokens == (11, 12, 13, 14)
    assert result.sources == ('root', 'q1_local', 'history', 'history')
    assert not hasattr(result, 'hidden') and not hasattr(result, 'kv')


def test_index_and_per_key_memory_are_bounded_without_erasing_conflicts():
    memory = index(max_contexts=5)
    for token in range(50):
        memory.append(token)
    assert memory.context_count == 5 and memory.evicted_contexts > 0
    limited = index((10, 11, 12, 77, 10, 11, 13), max_continuations=1)
    assert limited.candidate((99, 10, 11), cycle=0).tokens == (11,)


def test_overlay_scan_is_bounded():
    memory = index(max_overlay_rows=1)
    overlay = (((1, 10, 11), (12,), 0), ((2, 30, 31), (40,), 0))
    assert memory.candidate((99, 10, 11), overlay, cycle=0, source='q1_local').tokens == (11,)


def test_one_q1_row_cannot_synthesize_an_unbounded_alias_loop():
    memory = index()
    overlay = (((99, 11, 11), (11,), 0),)
    result = memory.candidate((88, 11, 11), overlay, cycle=0, budget=8, source='q1_local')
    assert result.tokens == (11, 11) and not result.accepted
    assert result.statistics['q1_consumed_rows'] == 1


def test_repeated_history_edges_are_allowed_but_accounted():
    result = index((10, 11, 10, 11, 10, 11)).candidate((99, 10, 11), cycle=0, budget=8)
    assert len(result.tokens) == 8 and result.statistics['history_reused_edges'] > 0


@pytest.mark.parametrize('budget', [1, 2, 3, 4, 8])
def test_budget_includes_the_fixed_root(budget):
    memory = index((10, 11, 10, 11, 10, 11, 10, 11))
    result = memory.candidate((99, 10, 11), cycle=0, budget=budget)
    assert len(result.tokens) == budget
    assert result.tokens[0] == 11 and result.accepted == (budget >= 3)


@pytest.mark.parametrize('kwargs', [
    {'min_suffix': 1}, {'min_suffix': 4}, {'max_suffix': 10},
    {'min_support': 0}, {'min_confidence': 0.5}, {'min_confidence': 1.1},
    {'max_contexts': 0}, {'max_continuations': 0}, {'max_overlay_rows': 0},
])
def test_invalid_configuration(kwargs):
    params = dict(ngram=10, max_suffix=3)
    params.update(kwargs)
    with pytest.raises(ValueError):
        TailCandidateIndex((), **params)


@pytest.mark.parametrize('kwargs', [{'budget': 0}, {'cycle': -1}, {'min_path': 1}, {'source': 'global_speculative'}])
def test_invalid_candidate_request(kwargs):
    options = dict(cycle=0)
    options.update(kwargs)
    with pytest.raises(ValueError):
        index().candidate((10, 11), **options)


def test_empty_or_negative_context_and_malformed_overlay_fail_closed():
    memory = index()
    for context in ((), (10, -1)):
        with pytest.raises(ValueError):
            memory.candidate(context, cycle=0)
    with pytest.raises(ValueError, match='2 or 3 fields'):
        memory.candidate((10, 11), (((10, 11),),), cycle=0, source='q1_local')
