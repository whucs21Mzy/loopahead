from types import SimpleNamespace

import pytest

from sglang_recurrent.loopspec.continuous_coverage import ContinuousCoverageLedger


def lane(index, context, branch=None, first_token=None):
    return SimpleNamespace(index=index, context=tuple(context), token=context[-1],
                           branch=index if branch is None else branch, first_token=first_token)


def stream(pattern, *, cycles=None, cohorts=None, roots=None, q1_predictions=None):
    ledger = ContinuousCoverageLedger()
    context = (900, 10)  # Prompt token 900, already-produced completion token 10.
    for index, used in enumerate(pattern, 1):
        row = lane(index, context, first_token=q1_predictions[index - 1] if q1_predictions else None)
        if used:
            ledger.cache_used(row, cohort=cohorts[index - 1] if cohorts else None,
                              is_root=roots[index - 1] if roots else None)
        ledger.committed(row, index + 10, cycles[index - 1] if cycles else index)
        context += (index + 10,)
    return ledger


def test_decode_denominator_excludes_prefill_and_counts_actual_cache_only():
    ledger = stream([False, True, True, False])
    stats = ledger.stats()
    assert stats["start_index"] == 1
    assert stats["committed_positions"] == 4
    assert stats["covered_positions"] == stats["uncovered_positions"] == 2
    assert stats["coverage_ratio"] == stats["coverage_ge2_ratio"] == 0.5
    assert stats["coverage_ge3_ratio"] == 0


def test_runs_cross_cohorts_and_cycles_without_counting_overlap_twice():
    ledger = stream([True] * 5, cycles=[4, 4, 5, 7, 7],
                    cohorts=["a", "a", "b", "b", "c"],
                    roots=[True, False, True, False, None])
    stats = ledger.stats(9)
    assert stats["covered_positions"] == stats["max_covered_run"] == 5
    assert stats["covered_runs"] == stats["covered_runs_ge2"] == stats["covered_runs_ge3"] == 1
    assert stats["covered_run_tokens_ge2"] == stats["covered_run_tokens_ge3"] == 5
    assert stats["covered_root_positions"] == stats["covered_nonroot_positions"] == 2
    assert stats["covered_unknown_positions"] == 1
    assert stats["adjacent_cohort_transitions"] == 2
    assert stats["adjacent_covered_pairs"] == 4
    assert stats["adjacent_covered_same_cycle_pairs"] == 2
    assert stats["adjacent_covered_cross_cycle_pairs"] == 2
    assert stats["adjacent_covered_cycle_distance"] == 3
    assert stats["no_commit_cycles"] == 6
    assert stats["max_no_commit_gap"] == 3


def test_root_only_reuse_is_not_claimed_as_additional_nonroot_work():
    stats = stream([True], roots=[True]).stats()
    assert stats["covered_root_positions"] == 1
    assert stats["covered_nonroot_positions"] == 0
    assert stats["covered_run_tokens_ge2"] == stats["grouped_extra_tokens"] == 0


def test_gaps_distinguish_internal_holes_from_prompt_and_eos_edges():
    stats = stream([False, False, True, True, False, False, False, True, False],
                   cohorts=[None, None, "a", "a", None, None, None, "b", None]).stats()
    assert stats["covered_runs"] == 2
    assert stats["uncovered_runs"] == 3
    assert stats["max_uncovered_run"] == 3
    assert stats["internal_gaps"] == 1
    assert stats["internal_gap_tokens"] == 3
    assert stats["gapped_cohort_transitions"] == 1
    assert stats["adjacent_cohort_transitions"] == 0


def test_grouped_final_metrics_are_not_identical_to_cached_coverage():
    stats = stream([False, True, True, False, True], cycles=[2, 2, 2, 4, 5]).stats(7)
    assert stats["commit_cycles"] == 3
    assert stats["covered_commit_cycles"] == 2
    assert stats["grouped_commit_cycles"] == 1
    assert stats["grouped_commit_tokens"] == stats["max_commit_group"] == 3
    assert stats["grouped_extra_tokens"] == stats["grouped_covered_tokens"] == 2
    assert stats["committed_positions"] - stats["commit_cycles"] == stats["grouped_extra_tokens"]
    assert stats["no_commit_cycles"] == 4


def test_duplicate_use_and_later_provenance_enrichment_are_exactly_once():
    ledger = ContinuousCoverageLedger()
    row = lane(1, [10])
    ledger.cache_used(row)
    ledger.cache_used(row, cohort=3, is_root=False)
    ledger.cache_used(row)
    ledger.committed(row, 11, 1)
    stats = ledger.stats()
    assert stats["cache_used_events"] == 3
    assert stats["cache_used_duplicate_events"] == 2
    assert stats["cache_used_unique_lanes"] == stats["covered_nonroot_positions"] == 1
    with pytest.raises(RuntimeError, match="consecutive"):
        ledger.committed(row, 11, 1)
    with pytest.raises(RuntimeError, match="after its FINAL"):
        ledger.cache_used(row)


def test_other_branch_or_other_prefix_never_claims_physical_reuse():
    ledger = ContinuousCoverageLedger()
    ledger.cache_used(lane(1, [99, 10], branch=8), cohort="bad")
    ledger.cache_used(lane(1, [98, 10], branch=9), cohort="wrong prefix")
    ledger.committed(lane(1, [99, 10], branch=1), 11, 3)
    assert ledger.stats()["covered_positions"] == 0
    assert ledger.stats()["pending_cache_lanes"] == 0


def test_full_context_guard_even_when_input_token_is_identical():
    ledger = ContinuousCoverageLedger()
    ledger.cache_used(lane(1, [98, 10], branch=1))
    with pytest.raises(RuntimeError, match="cached input/context"):
        ledger.committed(lane(1, [99, 10], branch=1), 11, 3)
    with pytest.raises(RuntimeError, match="identity changed"):
        ledger.cache_used(lane(1, [99, 10], branch=1))
    assert ledger.stats()["committed_positions"] == 0


def test_all_final_contexts_must_extend_actual_previous_prediction():
    ledger = ContinuousCoverageLedger()
    ledger.committed(lane(1, [99, 10]), 11, 1)
    with pytest.raises(RuntimeError, match="full context"):
        ledger.committed(lane(2, [98, 10, 11]), 12, 2)
    with pytest.raises(RuntimeError, match="full context"):
        ledger.committed(lane(2, [99, 10, 12]), 13, 2)
    ledger.committed(lane(2, [99, 10, 11]), 12, 2)


def test_cache_provenance_cannot_be_reassigned_to_overlapping_cohort():
    ledger = ContinuousCoverageLedger()
    row = lane(1, [10])
    ledger.cache_used(row, cohort="first", is_root=True)
    with pytest.raises(RuntimeError, match="provenance"):
        ledger.cache_used(row, cohort="second")
    with pytest.raises(RuntimeError, match="provenance"):
        ledger.cache_used(row, is_root=False)


def test_monotone_cycles_and_consecutive_positions_required():
    ledger = ContinuousCoverageLedger()
    with pytest.raises(RuntimeError, match="positive"):
        ledger.committed(lane(1, [10]), 11, 0)
    ledger.committed(lane(1, [10]), 11, 3)
    with pytest.raises(RuntimeError, match="monotone"):
        ledger.committed(lane(2, [10, 11]), 12, 2)
    with pytest.raises(RuntimeError, match="consecutive"):
        ledger.committed(lane(3, [10, 11, 12]), 13, 4)


def test_retain_and_idempotent_close_do_not_inflate_final_coverage():
    ledger = ContinuousCoverageLedger()
    row = lane(1, [10])
    ledger.cache_used(row)
    ledger.cache_used(lane(2, [10, 11]))
    ledger.cache_used(lane(2, [10, 20], branch=8))
    ledger.retain([row, 2])
    ledger.committed(row, 11, 2)
    assert ledger.stats()["cache_used_uncommitted_pruned"] == 1
    assert ledger.stats()["pending_cache_lanes"] == 1
    ledger.close(4)
    previous = ledger.metrics()
    ledger.close(4)
    assert ledger.metrics() == previous
    assert ledger.stats()["covered_positions"] == 1
    assert ledger.stats()["no_commit_cycles"] == 3
    assert ledger.stats()["pending_cache_lanes"] == 0
    with pytest.raises(RuntimeError, match="closed"):
        ledger.cache_used(row)
    with pytest.raises(RuntimeError, match="closed"):
        ledger.committed(lane(2, [10, 11]), 12, 4)


def test_empty_request_and_invalid_horizon():
    ledger = ContinuousCoverageLedger()
    assert ledger.stats()["coverage_ratio"] == 0
    ledger.close(0)
    assert ledger.stats()["observed_cycles"] == 0
    assert ledger.stats()["no_commit_cycles"] == 0
    other = stream([True], cycles=[4])
    with pytest.raises(ValueError, match="precedes"):
        other.close(3)
    assert other.stats()["pending_cache_lanes"] == 0
    other.close(4)


def test_q1_correction_breaks_confirmed_run_but_not_physical_reuse_run():
    stats = stream([True] * 6, q1_predictions=[11, 12, 999, 14, 15, 16]).stats()
    assert stats["covered_positions"] == stats["max_covered_run"] == 6
    assert stats["covered_runs"] == 1
    assert stats["coverage_ge3_ratio"] == 1
    assert stats["covered_q1_compared"] == 6
    assert stats["covered_q1_matched"] == stats["confirmed_positions"] == 5
    assert stats["covered_q1_mismatched"] == stats["unconfirmed_positions"] == 1
    assert stats["covered_q1_unknown"] == 0
    assert stats["confirmed_runs"] == stats["confirmed_runs_ge2"] == 2
    assert stats["confirmed_runs_ge3"] == 1
    assert stats["max_confirmed_run"] == stats["confirmed_run_tokens_ge3"] == 3
    assert stats["confirmed_run_tokens_ge2"] == 5
    assert stats["confirmed_ratio"] == stats["confirmed_ge2_ratio"] == 5 / 6
    assert stats["confirmed_ge3_ratio"] == 0.5
    assert stats["covered_q1_agreement_ratio"] == 5 / 6


def test_unknown_prediction_is_not_a_match_or_mismatch_and_breaks_confirmed_run():
    stats = stream([True] * 5, q1_predictions=[11, 12, None, 14, 15]).stats()
    assert stats["covered_positions"] == 5
    assert stats["covered_q1_compared"] == stats["covered_q1_matched"] == 4
    assert stats["covered_q1_mismatched"] == 0
    assert stats["covered_q1_unknown"] == 1
    assert stats["confirmed_runs"] == 2
    assert stats["max_confirmed_run"] == 2
    assert stats["confirmed_run_tokens_ge2"] == 4
    assert stats["confirmed_run_tokens_ge3"] == 0
    assert stats["confirmed_ratio"] == 4 / 5
    assert stats["covered_q1_agreement_ratio"] == 1


def test_uncached_native_q1_match_is_not_confirmed_tree_coverage():
    stats = stream([True, False, True], q1_predictions=[11, 12, 13]).stats()
    assert stats["covered_positions"] == stats["covered_q1_compared"] == 2
    assert stats["confirmed_positions"] == stats["confirmed_runs"] == 2
    assert stats["confirmed_run_tokens_ge2"] == 0
    assert stats["unconfirmed_positions"] == 1
    assert stats["confirmed_ratio"] == 2 / 3


def test_missing_q1_field_is_unknown_and_zero_comparisons_do_not_imply_matches():
    ledger = ContinuousCoverageLedger()
    row = lane(1, [10])
    del row.first_token
    ledger.cache_used(row)
    ledger.committed(row, 11, 1)
    stats = ledger.stats()
    assert stats["covered_positions"] == stats["covered_q1_unknown"] == 1
    assert stats["covered_q1_compared"] == stats["confirmed_positions"] == 0
    assert stats["covered_q1_agreement_ratio"] == stats["confirmed_ratio"] == 0
    assert stats["committed_positions"] == stats["confirmed_positions"] + stats["unconfirmed_positions"]
