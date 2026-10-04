from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.echo_tree import EchoQ1TwoTierMemory
from sglang_recurrent.loopspec.q1_context_witness import Q1ContextWitness
from sglang_recurrent.loopspec.q1_evidence import Q1TopKEvidence
from test_q1_computed import executor


def base(row=(90, 91, 92), span=1, scope='suffix'):
    return Q1TopKEvidence(row, 'backoff', span, scope)


def pub(cache, context, row=(10, 11, 12), prediction=10, *, cycle=1, source='ordinary'):
    return cache.publish(context, row, prediction, input_index=len(context),
        position=100 + len(context), source=source, available_cycle=cycle)


def test_full_source_identity_native_argmax_and_exact_provenance():
    m = Q1ContextWitness('context')
    pub(m, (1, 2, 3), (9, 10, 11), 10)
    exact = m.choose((1, 2, 3), base(), cycle=1)
    assert exact == Q1TopKEvidence((10, 9, 11), 'witness', 3, 'full_context')
    # Matching suffix but wrong retained origin/ancestor is not eligible.
    assert m.choose((8, 2, 3), base(), cycle=1) == base()
    assert not m.receipts


def test_exact_computed_baseline_wins_even_when_witness_disagrees():
    m = Q1ContextWitness('mix')
    pub(m, (1, 2, 3))
    known = base((40, 41), 3, 'full_context')
    assert m.choose((1, 2, 3), known) is known
    assert not m.counts['queries'] and not m.receipts


def test_available_cycle_peek_and_earliest_duplicate_are_preserved():
    m = Q1ContextWitness('context')
    pub(m, (1, 2, 3), cycle=4)
    assert not pub(m, (1, 2, 3), cycle=8, source='cached')
    query = (1, 2, 3, 4, 3)
    assert m.choose(query, base(), cycle=3) == base()
    before = dict(m.counts)
    assert m.choose(query, base(), cycle=4, record=False).row == (10, 11, 12)
    assert dict(m.counts) == before and not m.receipts


def test_retains_distinct_full_contexts_prefers_longer_match_over_recency():
    m = Q1ContextWitness('context')
    a, b = (1, 2, 3), (1, 2, 3, 4, 3)
    pub(m, a)
    pub(m, b, (20, 21, 22), 20)
    query = b + (9, 2, 3)
    result = m.choose(query, base())
    assert result.row == (10, 11, 12) and result.matched_tokens == 2
    assert result.scope == 'suffix'  # Complete source != complete query!
    assert len(m.rows) == 2
    assert m.choose(query, base(span=3)) == base(span=3)


def test_equal_suffix_uses_surrounding_context_before_newest_alias():
    m = Q1ContextWitness('context')
    a = (1, 2, 3)
    b = a + tuple(range(30, 50)) + (8, 3)
    query = b + (1, 2, 7, 3)
    pub(m, a)
    pub(m, b, (20, 21, 22), 20)
    # Both end in 3, but a shares 1,2 and their pair with the query window.
    # Use a separated window to prevent b's just-appended context dominating.
    query = b + (1, 2) * 10 + (7, 3)
    assert m.choose(query, base()).row[0] == 10


def test_mixture_keeps_best_native_first_and_width_and_distinct_alternatives():
    m = Q1ContextWitness('mix')
    a = (1, 2, 3)
    b = a + (4, 3)
    pub(m, a, (10, 11, 12), 10)
    pub(m, b, (20, 21, 22), 20)
    result = m.choose(b + (5, 3), base())
    assert result.row == (20, 10, 21)


def test_shadow_assesses_only_preverification_receipt_and_only_once():
    m = Q1ContextWitness('shadow')
    pub(m, (1, 2, 3))
    ctx = (1, 2, 3, 4, 3)
    assert m.choose(ctx, base()) == base()
    assert not m.counts['compared']
    assert m.receipts[ctx] == ((90, 91, 92), (10, 11, 12), (10, 11, 12), (90, 91, 10))
    pub(m, ctx, (11, 10, 12), 10, source='tree')
    assert m.counts['compared'] == m.counts['context_gain_top1'] == 1
    assert m.counts['baseline_top1'] == 0 and not m.receipts
    # Exact known-context lookup and repeated publication do not inflate hits.
    m.choose(ctx, base())
    pub(m, ctx, (11, 10, 12), 10, cycle=2, source='cached')
    assert m.counts['compared'] == 1 and not m.receipts


def test_rejected_branch_prune_keeps_consumed_ancestors_and_checks_monotonicity():
    m = Q1ContextWitness('context')
    for ctx in ((1, 2, 3), (1, 2, 3, 4), (1, 2, 3, 9)):
        pub(m, ctx)
    m.prune((1, 2, 3, 4))
    assert list(m.rows) == [(1, 2, 3), (1, 2, 3, 4)]
    assert not pub(m, (1, 2, 3, 9))
    with pytest.raises(ValueError, match='monotone'):
        m.prune((1, 2, 3, 9))
    assert list(m.rows) == [(1, 2, 3), (1, 2, 3, 4)]


def test_delta_prune_matches_full_reference_through_multi_input_commits():
    from sglang_recurrent.loopspec.q1_context_witness import compatible
    m = Q1ContextWitness('context')
    contexts = ((1, 2), (1, 2, 3), (1, 2, 3, 4), (1, 2, 3, 9),
                (1, 2, 3, 4, 5), (1, 2, 3, 4, 8), (1, 2, 3, 4, 5, 6, 7))
    for ctx in contexts:
        pub(m, ctx)
    remaining = set(contexts)
    for committed in ((1, 2, 3), (1, 2, 3, 4, 5, 6), (1, 2, 3, 4, 5, 6, 7)):
        remaining = {ctx for ctx in remaining if compatible(ctx, committed)}
        m.prune(committed)
        assert set(m.rows) == remaining
        assert set(m.pending_contexts) == {ctx for ctx in remaining if len(ctx) > len(committed)}


def test_shadow_provenance_does_not_change_overlay_dedup_or_retention():
    from sglang_recurrent.loopspec.pipeline import PipelineLane
    off, shadow = executor(), executor(context_witness_mode='shadow')
    lanes = [PipelineLane(0, 1, 3, context=(1, 2, 3)) for _ in range(2)]
    # Many repeated bounded keys, exceeding the overlay cap if provenance
    # accidentally makes identical preexisting rows count as distinct.
    for i in range(100):
        for ex, lane in zip((off, shadow), lanes):
            lane.context += (1, 2, 3)
            ex.extend_q1_tree_overlay(lane, NS(q1_topk=(4, 5)), produced_cycle=i)
        assert lanes[0].q1_tree_logit_overlay == lanes[1].q1_tree_logit_overlay
    assert len(lanes[0].q1_tree_logit_overlay) == 1


def test_repair_keeps_main_and_first_alternative_and_adds_only_one_absent_token():
    m = Q1ContextWitness('repair')
    pub(m, (1, 2, 3), (10, 11, 12, 13), 10)
    query = (1, 2, 3, 4, 3)
    old = base((90, 91, 92, 93))
    found = m.choose(query, old)
    assert found.row == (90, 91, 10, 92) and len(found.row) == len(old.row)
    for old in (base((10, 11, 12, 13)), base((90, 91))):
        assert m.choose(query, old) is old


def test_incompatible_query_cannot_create_receipt_after_final_rejection():
    m = Q1ContextWitness('shadow')
    pub(m, (1, 2, 3))
    m.prune((1, 2, 3, 4))
    assert m.choose((1, 2, 3, 9, 3), base()) == base()
    assert not m.receipts


def test_bounds_remove_bucket_entries_and_receipts():
    m = Q1ContextWitness('mix', max_rows=3, per_token=2, max_receipts=2)
    for n in range(1, 6):
        pub(m, (1,) * n)
    assert len(m.rows) == len(m.buckets[1]) == 2
    for n in range(6, 10):
        m.choose((1,) * n, base())
    assert len(m.receipts) == 2 and m.counts['receipt_evicted'] == 2
    for ctx in ((1, 2), (1, 3), (1, 4)):
        pub(m, ctx)
    assert len(m.rows) == sum(map(len, m.buckets.values())) == 3
    assert 1 not in m.buckets
    assert set(m.pending_contexts) == set(m.rows)


@pytest.mark.parametrize('index,position', [(4, 103), (3, 104)])
def test_identity_changes_are_transactionally_rejected(index, position):
    m = Q1ContextWitness('context')
    pub(m, (1, 2, 3))
    before = dict(m.counts), dict(m.rows)
    with pytest.raises(ValueError, match='origin/absolute position'):
        m.publish((1, 2, 3), (10,), 10, input_index=index, position=position,
            source='ordinary', available_cycle=1)
    assert before == (dict(m.counts), dict(m.rows))


@pytest.mark.parametrize('flag', ['online_updates', 'promote_topk', 'allow_branch_overlay'])
def test_memory_ablation_gates_apply_to_witness(flag):
    ex = executor(context_witness_mode='context', **{flag: False})
    assert ex.tree_memory.context_witness is None


def test_runtime_publishes_selected_actual_predictions_without_independent_work():
    ex = executor(context_witness_mode='context')
    ex._publish_computed_q1_path((1, 2, 3), 1, (3, 4), ((99, 4), (98, 5)),
        source='tree', next_token=5)
    rows = ex.tree_memory.context_witness.rows
    assert rows[(1, 2, 3)].topk == (4, 99)
    assert rows[(1, 2, 3, 4)].topk == (5, 98)
    assert (1, 2, 3, 4, 5) not in rows
    ex.tree_memory.commit((1, 2, 3), (4, 99), 4, cycle=5)
    assert (1, 2, 3) in rows  # Historical evidence survives its final commit.
    assert (1, 2, 3) not in ex.tree_memory.computed_logits.rows


def test_ordinary_native_argmax_is_not_overwritten_by_topk_tie_order():
    from sglang_recurrent.loopspec.pipeline import PipelineLane
    ex = executor(context_witness_mode='context')
    lane = PipelineLane(0, 1, 3, context=(1, 2, 3))
    ex._record_endpoint_topk(lane, 'q1', (8, 9, 8, 7))
    assert ex.tree_memory.context_witness.rows[lane.context].topk == (8, 9, 7)
    assert lane.q1_topk == (9, 8, 7)  # Legacy data/authorization unchanged.


def test_shadow_preserves_legacy_lookup_and_off_has_no_new_state():
    args = dict(suffix_backoff=1, suffix_min_support=1, suffix_longest=True)
    make = lambda mode: EchoQ1TwoTierMemory(NS(insert=lambda _: None, build=lambda: None),
        (1, 2, 3), 3, context_witness_mode=mode, **args)
    off, shadow = make('off'), make('shadow')
    assert off.context_witness is None
    for memory in (off, shadow):
        memory.commit((1, 2, 3), (90, 91), 4, cycle=1)
    pub(shadow.context_witness, (1, 2, 3), (10, 11), 10)
    for ctx in ((1, 2, 3), (1, 2, 3, 4, 3), (99, 3), (77, 8)):
        assert off.lookup_topk(ctx) == shadow.lookup_topk(ctx)


def test_cpu_only_module_and_publication_have_no_device_operations():
    import inspect
    from sglang_recurrent.loopspec import q1_context_witness
    source = inspect.getsource(q1_context_witness)
    assert all(word not in source for word in ('import torch', '.forward(', '.cpu(', '.synchronize('))
