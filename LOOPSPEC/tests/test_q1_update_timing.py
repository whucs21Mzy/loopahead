"""Update eligibility never changes q1 readouts, final authority, or KV/state."""
from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree, EchoQ1TwoTierMemory
from sglang_recurrent.loopspec.q1_update_timing import Q1UpdateTimingLedger, parse_q1_update_timing


class Automaton:
    def __init__(self):
        self.inserted = []

    def insert(self, values):
        self.inserted.append(tuple(values))

    def build(self):
        pass


def memory(timing, **kwargs):
    return EchoQ1TwoTierMemory(Automaton(), (1, 2, 3), 3,
        q1_update_timing=timing, track_update_timing=True, **kwargs)


def executor(timing, *, delay=0):
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
    ex = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
    ex.echo_q1_tree = ex.echo_ordinary_q1_topk = True
    ex.echo_ordinary_q2_topk = ex.echo_q1_tree_target_logits = False
    ex.tree_memory = memory(timing, computed_logits_mode='available')
    ex.metrics = {'pipeline_cycles': 4}
    ex.request = NS(prefill_len=2)
    ex.decisions = NS(topk_offset=1)
    ex.echo_q1_tree_overlay_delay_cycles = delay
    ex.ordinary_q1_topk_rows = 0
    ex.record_tree_cache_use = lambda lane: None
    return ex


@pytest.mark.parametrize('timing', ['history_only', 'committed', 'early'])
def test_same_q1_readout_becomes_visible_at_the_requested_time_only(timing):
    from sglang_recurrent.loopspec.pipeline import PipelineLane
    ex = executor(timing)
    lane = PipelineLane(7, 1, 3, state=70, context=(1, 2, 3))
    ex._record_endpoint_topk(lane, 'q1', (4, 4, 5, 6))
    assert lane.q1_topk == (4, 5, 6) and ex.ordinary_q1_topk_rows == 1
    assert lane.state == 70 and lane.stage == 7
    row, source = ex.tree_memory.lookup_topk(lane.context, lane.q1_tree_logit_overlay,
        current_cycle=5)
    assert row == ((4, 5, 6) if timing == 'early' else None)
    assert not ex.tree_memory._topk_by_context
    ex.tree_memory.commit(lane.context, lane.q1_topk, 4, cycle=8)
    assert ex.tree_memory.automaton.inserted[-1] == (2, 3, 4)
    final_row, _ = ex.tree_memory.lookup_topk(lane.context, (), current_cycle=8)
    assert final_row == (None if timing == 'history_only' else (4, 5, 6))
    counts = ex.tree_memory.update_timing_ledger.counts
    assert counts['final_inputs_with_q1_row'] == 1 and counts['q1_topk_final_matches'] == 1
    assert counts['promoted_final_rows'] == int(timing != 'history_only')
    assert counts['precommit_same_q1_row_final_inputs'] == int(timing == 'early')
    assert counts['precommit_lead_cycles'] == (3 if timing == 'early' else 0)
    assert ex.tree_memory.update_timing_ledger.metrics()[
        'q1_tree_coverage_update_timing_host_seconds'] > 0


@pytest.mark.parametrize('timing', ['history_only', 'committed', 'early'])
@pytest.mark.parametrize('stages,step', [(4, 1), (16, 2), (32, 8), (64, 16)])
def test_cached_q1_execution_and_pipeline_progress_do_not_depend_on_memory_publication(timing, stages, step):
    from sglang_recurrent.loopspec.pipeline import PipelineLane, PipelineSchedule, PrefetchedQ1Node
    ex = executor(timing)
    ex.schedule = PipelineSchedule(stages, step)
    cached = PrefetchedQ1Node(3, 70, 4, 170, q1_topk=(4, 5))
    lane = PipelineLane(0, 1, 3, state=70, context=(1, 2, 3), prefetched_q1=cached)
    result = ex._consume_cached_q1_result(lane)
    assert (result.state, result.prediction, result.proposed) == (70, 4, True)
    assert lane.q1_topk == (4, 5) and lane.prefetched_q1 is None and lane.stage == 0
    assert bool(lane.q1_tree_logit_overlay) == (timing == 'early')
    assert ex.tree_memory.promoted_topk_rows == 0


@pytest.mark.parametrize('timing', ['history_only', 'committed'])
def test_every_provisional_cache_channel_is_disabled(timing):
    mem = memory(timing, computed_logits_mode='available', future_logits_mode='all',
        context_witness_mode='context', suffix_backoff=1, suffix_local=True)
    assert mem.computed_logits is mem.future_logits is mem.context_witness is None
    assert not mem.allow_branch_overlay
    overlay = (((1, 2, 3), (4, 5), 0), ((9, 9, 3), (6, 7), 0))
    assert mem.lookup_topk((1, 2, 3), overlay, current_cycle=10) == (None, None)
    assert mem.lookup_topk((8, 8, 3), overlay, current_cycle=10) == (None, None)
    # Defense in depth: an accidentally attached cache still cannot escape
    # the policy. These stand-ins must never be queried.
    def forbidden(*args, **kwargs):
        raise AssertionError('Uncommitted cache was queried')
    mem.computed_logits = NS(lookup=forbidden)
    mem.future_logits = NS(lookup=forbidden)
    mem.context_witness = NS(choose=forbidden)
    assert mem.lookup_topk((1, 2, 3), overlay, current_cycle=10) == (None, None)


def test_committed_mode_keeps_suffix_learning_and_the_original_q1_row():
    mem = memory('committed', suffix_backoff=1, suffix_min_support=1, suffix_local=True)
    mem.commit((1, 2, 3), (4, 5), 99, cycle=8)
    # A final rejection of q1 top1 does not replace the q1 row by final logits.
    assert mem.lookup_topk((1, 2, 3), (((1, 2, 3), (88,), 0),)) == ((4, 5), 'committed')
    assert mem.lookup_topk((8, 8, 3), (((9, 9, 3), (77,), 0),)) == ((4, 5), 'backoff')
    assert mem.update_timing_ledger.counts['q1_top1_final_matches'] == 0


def test_early_mode_still_obeys_availability_cycle_and_readonly_admission():
    from sglang_recurrent.loopspec.pipeline import PipelineLane
    ex = executor('early', delay=2)
    lane = PipelineLane(7, 1, 3, context=(1, 2, 3))
    ex._record_endpoint_topk(lane, 'q1', (4, 4, 5))
    assert ex.tree_memory.lookup_topk(lane.context, (), current_cycle=6) == (None, None)
    before = dict(ex.tree_memory.update_timing_ledger.counts)
    assert ex.tree_memory.lookup_topk(lane.context, (), current_cycle=7,
        record_lookup=False) == ((4, 5), 'computed')
    assert dict(ex.tree_memory.update_timing_ledger.counts) == before
    assert ex.tree_memory.lookup_topk(lane.context, (), current_cycle=7) == ((4, 5), 'computed')


def test_future_rows_retain_full_prefix_rejection_in_early_mode():
    mem = memory('early', future_logits_mode='all')
    mem.future_logits.stage((1, 2, 3), EchoQ1Tree.from_chain((3, 4, 5)),
        ((4,), (5,), (6,)), (0, 1), available_cycle=2, bonus_token=5)
    assert mem.lookup_topk((1, 2, 3, 4), current_cycle=2) == ((5,), 'future')
    mem.commit((1, 2, 3), (4,), 99, cycle=4)
    assert not mem.future_logits.rows and not mem.update_timing_ledger.pending
    assert mem.update_timing_ledger.counts['pruned_offpath_contexts'] == 1


@pytest.mark.parametrize('timing', ['history_only', 'committed', 'early'])
def test_timing_modes_preserve_the_original_complete_commit_context_checks(timing):
    mem = memory(timing, computed_logits_mode='available')
    before = list(mem.committed_tokens), list(mem.automaton.inserted)
    with pytest.raises(ValueError, match='exact committed context suffix'):
        mem.commit((9, 2, 3), (4, 5), 4, cycle=8)
    assert (mem.committed_tokens, mem.automaton.inserted) == before
    assert not mem.update_timing_ledger.counts
    mem.commit((2, 3), (4, 5), 4, cycle=8)
    with pytest.raises(ValueError, match='context origin changed'):
        mem.commit((3, 4), (5,), 5, cycle=9)
    assert mem.committed_tokens == [1, 2, 3, 4]


def test_ledger_counts_unique_final_contexts_separately_from_repeated_lookup_events():
    ledger = Q1UpdateTimingLedger()
    for cycle in (2, 3, 4):
        ledger.lookup((1, 2, 3), (4, 5), 'computed', cycle=cycle, committed_row=None)
    ledger.lookup((1, 2, 3, 4), (6,), 'overlay', cycle=4, committed_row=(7,))
    ledger.lookup((1, 2, 3, 9), (8,), 'overlay', cycle=4, committed_row=(8,))
    ledger.commit((1, 2, 3), (4, 5), 4, cycle=6, promoted=True)
    assert ledger.counts['provisional_hits'] == 5
    assert ledger.counts['provisional_no_global_row_hits'] == 3
    assert ledger.counts['precommit_same_q1_row_final_inputs'] == 1
    assert ledger.counts['precommit_same_q1_row_lookup_events'] == 3
    assert ledger.counts['precommit_lead_cycles'] == 4
    assert ledger.counts['pruned_offpath_contexts'] == 1
    assert list(ledger.pending) == [(1, 2, 3, 4)]


def test_ledger_different_early_row_is_not_credited_as_the_final_q1_row():
    ledger = Q1UpdateTimingLedger()
    ledger.lookup((1, 2, 3), (9,), 'overlay_backoff', cycle=2, committed_row=(4,))
    ledger.commit((1, 2, 3), (4,), 4, cycle=6, promoted=True)
    assert ledger.counts['final_inputs_with_precommit_use'] == 1
    assert ledger.counts['precommit_same_q1_row_final_inputs'] == 0
    assert ledger.counts['precommit_lead_observations'] == 0


def test_timing_ledger_capacity_is_bounded_and_default_is_no_extra_accounting():
    ledger = Q1UpdateTimingLedger(max_contexts=2)
    for root in range(5):
        ledger.lookup((root,), (root + 1,), 'overlay', cycle=0, committed_row=None)
    assert len(ledger.pending) == 2 and ledger.counts['evicted_contexts'] == 3
    mem = EchoQ1TwoTierMemory(Automaton(), [1, 2, 3], 3)
    assert mem.q1_update_timing == 'early' and mem.update_timing_ledger is None


@pytest.mark.parametrize('invalid', ['', 'final', 'off', '0', '1'])
def test_invalid_update_policy_fails_closed(invalid):
    with pytest.raises(ValueError, match='history_only, committed, or early'):
        parse_q1_update_timing(invalid)
