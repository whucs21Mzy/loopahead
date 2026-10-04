from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.ordinary_causal import causal_stage_ready
from sglang_recurrent.loopspec.ordinary_repair import OrdinaryRepairPolicy
from sglang_recurrent.loopspec.pipeline import (
    PipelineLane, _birth_ordinary_repairs, _restore_ordinary_readout_children, continue_pipelined)
from test_ordinary_repair import RepairExecutor, parent, leaf


def policy(mode='tails', *, maximum=4, second=24, span=2):
    return OrdinaryRepairPolicy(stages=32, step_size=8, second_loop=second,
        mode='top2_critical', max_leaves=maximum, span=span, min_gain=.025,
        continuation='keep', early_successors=mode)


@pytest.mark.parametrize('change', [dict(early_successors='invalid'),
    dict(second_loop=None), dict(mode='top2'), dict(span=1)])
def test_unsupported_early_successors_fail(change):
    kwargs = dict(stages=32, step_size=8, second_loop=24, mode='top2_critical',
                  span=2, early_successors='tails')
    with pytest.raises(ValueError):
        OrdinaryRepairPolicy(**(kwargs | change))


def test_q2_spares_compute_for_true_tail_without_evicting_fallback_state():
    for mode, expected in [('off', 0), ('spare', 1), ('tails', 1)]:
        p = policy(mode)
        owner = parent(stage=16)
        head = leaf(stage=8, state=100, first_token=11, q1_topk=(11, 12))
        rows = [owner, head]
        p.born(head)
        for i in range(3):
            root = parent(index=2, branch=10 + 2 * i, context=(90, 4, 100 + i),
                          token=100 + i, first_token=110 + i, q1_topk=())
            alternate = leaf(branch=root.branch + 1, parent_branch=root.branch,
                token=200 + i, context=root.context + (200 + i,), stage=8, state=300 + i)
            p.born(alternate)
            rows.extend([root, alternate])
            p.observe_q2(root, root.first_token, rows)
        original = {r.branch: (r.stage, r.state, r.context) for r in rows}
        executor = NS(_ordinary_repair=p, schedule=NS(max_rows=64, proposal_stage=7))
        before = len(rows)
        branch = _birth_ordinary_repairs(executor, rows, {}, 30, 100, 0)
        assert len(rows) - before == expected and branch == 30 + expected
        assert all((r.stage, r.state, r.context) == original[r.branch] for r in rows[:before])
        if expected:
            tail = rows[-1]
            assert tail.token == head.first_token and tail.parent_branch == head.branch
            assert tail.context == head.context + (11,) and tail.state is None and tail.stage == 0
            assert tail.q1_repair_depth == 1 and p.counts['early_tail_births'] == 1
            assert sum(r.q1_repair_dormant and not r.q1_repair_parked for r in rows) == 2
            assert sum(r.q1_repair_dormant for r in rows) == 5
        p.retain([])
        assert p.counts['births'] == p.counts['pruned_or_unconsumed']


def test_tail_priority_uses_actual_q1_readout_and_still_requires_cycle_lead():
    owner, head = parent(stage=16), leaf(stage=8, state=100, first_token=11, q1_topk=(99, 98))
    another = parent(branch=10, index=1, stage=8, q1_topk=(6, 7))
    for mode in ('spare', 'tails'):
        p = policy(mode)
        p.born(head)
        choices = p.candidates([owner, head, another], 0)
        assert choices[0] is (head if mode == 'tails' else another)
        assert p._plans[head.branch].token == 11  # Never q1_topk[0] or a guess.
        p.observe_q2(owner, head.token, [owner, head])
        assert head not in p.candidates([owner, head, another], 0)  # No remaining pre-hit lead.


def test_parked_subtree_reactivates_exact_progress_on_final_reversal():
    p = policy()
    owner = parent(stage=24)
    head = leaf(stage=24, state=100, first_token=11)
    tail = PipelineLane(16, 4, 11, state=101, branch=3, parent_branch=2,
        context=head.context + (11,), q1_repair_dormant=True, q1_repair_depth=1)
    p.born(head); p.born(tail)
    p.observe_q2(owner, 6, [owner, head, tail])
    assert head.q1_repair_parked and tail.q1_repair_parked
    assert p.reuse(owner, 7, [head], kind='final', cycle=6) is head
    ex = NS(_ordinary_repair=p, schedule=NS(proposal_stage=7, second_stage=23, max_rows=64),
            metrics={'pipeline_cycles': 6})
    assert _restore_ordinary_readout_children(ex, head, [head, tail], {2: 1, 3: 2}, 4, 20) == 4
    assert not head.q1_repair_dormant and not tail.q1_repair_dormant
    assert not head.q1_repair_parked and not tail.q1_repair_parked
    assert (head.stage, head.state, tail.stage, tail.state) == (24, 100, 16, 101)
    p.committed(head, 11); p.committed(tail, 12); p.retain([])
    assert p.counts['births'] == p.counts['final_used'] == 2


def test_parked_equal_stage_parent_is_not_a_same_batch_kv_producer():
    head = leaf(stage=8, state=100, first_token=11, q1_repair_parked=True)
    tail = PipelineLane(8, 4, 11, state=101, branch=3, parent_branch=2, origin_stage=7,
                        context=head.context + (11,), q1_repair_dormant=True)
    rows, parents = {2: head, 3: tail}, {2: None, 3: 2}
    assert not causal_stage_ready(tail, rows, parents, 7, {2})
    tail.stage = 0
    assert causal_stage_ready(tail, rows, parents, 7, {2})  # First K KV already exists.


def test_resident_storage_bound_does_not_create_unbounded_parked_rows():
    p = policy(maximum=2)
    owner = parent(stage=16)
    head = leaf(stage=8, state=100, first_token=11)
    p.born(head)
    dormant = [head]
    for i in range(3):
        saved = leaf(branch=10 + i, q1_repair_parked=True)
        p.born(saved); dormant.append(saved)
    assert head in p.candidates([owner, *dormant], 0)
    assert p.offer(head, [owner, *dormant]) is None
    assert p.counts['early_resident_capacity_skips'] == 1
    p.observe_ordinary_budget([owner, *dormant])
    assert p.counts['early_active_peak'] == 1 and p.counts['early_resident_peak'] == 4


def test_parking_rejects_changed_prefix_or_saved_input():
    for fault in ('receipt', 'parent'):
        p = policy()
        owner, head = parent(), leaf(stage=8, state=100)
        p.born(head)
        if fault == 'receipt':
            head.context = (0, 7)
        else:
            owner.context = (1, 2, 3)
        with pytest.raises(RuntimeError, match='identity|prefix'):
            p.observe_q2(owner, 6, [owner, head])


@pytest.mark.parametrize('schedule', [(32, 8, 16), (32, 8, 24), (24, 3, 12), (12, 2, 4)])
@pytest.mark.parametrize('mode', ['spare', 'tails'])
@pytest.mark.parametrize('eos', [False, True])
def test_early_real_successors_preserve_every_role_final_and_bounded_compute(schedule, mode, eos):
    class Executor(RepairExecutor):
        def __init__(self, early):
            super().__init__(*schedule, mode='top2_critical', span=2, max_leaves=4, min_gain=.025)
            self._ordinary_repair = OrdinaryRepairPolicy(stages=schedule[0], step_size=schedule[1],
                second_loop=schedule[2], mode='top2_critical', span=2, max_leaves=4,
                min_gain=.025, continuation='keep', early_successors=early)
            self.inputs = {}
            self.peak = 0

        def forward(self, rows):
            self.peak = max(self.peak, sum(r.q1_repair_dormant for r in rows))
            assert self.peak <= 4
            executing = {r.branch: r.stage + schedule[1] for r in rows}
            for row in rows:
                assert not row.q1_repair_parked
                identity = (row.index, row.token, row.context)
                assert self.inputs.setdefault(row.branch, identity) == identity
                if row.parent_branch in self.roles:
                    assert max(self.roles[row.parent_branch], executing.get(row.parent_branch, 0)) >= (
                        row.stage + schedule[1])
            return super().forward(rows)

        def should_stop(self, ids):
            return eos and len(ids) >= 27

    base, candidate = Executor('off'), Executor(mode)
    assert continue_pipelined(1, 65, candidate, initial_context=(90,)) == (
        continue_pipelined(1, 65, base, initial_context=(90,))) == list(range(1, 28 if eos else 66))
    assert candidate.final_ids == base.final_ids
    p, c = candidate._ordinary_repair, candidate._ordinary_repair.counts
    assert not p.receipts and not p.q2_tokens and not p.wavefront.rows
    assert c['births'] == c['final_used'] + c['pruned_or_unconsumed']
    assert c['early_active_peak'] <= 4 and c['early_resident_peak'] <= 8
