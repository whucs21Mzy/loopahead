import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location('long_repair',
    Path(__file__).resolve().parents[1] / 'scripts/benchmark_raven_long_repair.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_distinct_long_text_is_not_disqualified():
    result = module.quality(range(1024), eos_ids=[2048])
    assert result['repetition_eligible'] and result['first_eos_index'] is None
    assert result['repeated_8gram_fraction'] == 0


@pytest.mark.parametrize('period', [1, 2, 16, 64, 128])
def test_exact_periodic_loops_including_invisible_tokens_are_rejected(period):
    result = module.quality(list(range(2000, 2200)) + list(range(period)) * max(8, 512 // period), eos_ids=[0])
    assert not result['repetition_eligible']
    assert result['longest_periodic_run']['period'] == period


def test_internal_loop_is_detected_even_after_a_nonrepetitive_tail():
    result = module.quality(list(range(8)) * 64 + list(range(2000, 2256)))
    assert not result['repetition_eligible']
    assert result['longest_periodic_run']['length'] >= 512


def test_short_legitimate_syntax_repetitions_are_not_death_loops():
    result = module.quality(list(range(8)) * 10 + list(range(1000, 1944)))
    assert result['repetition_eligible']


def test_eos_boundary_is_recorded_without_implying_death_repetition():
    result = module.quality(list(range(1024)), eos_ids=[343])
    assert result['repetition_eligible']
    assert result['first_eos_index'] == 343 and result['post_first_eos_tokens'] == 680


def test_eos_dominated_nonperiodic_tail_is_rejected():
    result = module.quality([0 if i % 3 else i + 1 for i in range(1024)], eos_ids=[0])
    assert not result['repetition_eligible'] and 'EOS_dominated_tail' in result['reasons']


def test_bounded_screen_can_reject_periodic_tails_shorter_than_its_output_cap():
    ids = list(range(50, 114)) + [1, 2] * 60
    assert module.quality(ids)['repetition_eligible']  # Existing long-screen policy unchanged.
    strict = module.quality(ids, min_periodic_tokens=64)
    assert not strict['repetition_eligible']
    assert strict['longest_periodic_run']['period'] == 2
    assert strict['reasons'] == ['exact_periodic_run_at_least_64_tokens']
