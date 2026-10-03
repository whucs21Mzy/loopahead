from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.pipeline import PipelineLane
from sglang_recurrent.loopspec.raven_causal_block import (
    cohort_snapshot_redundant, frontier_block_plan, terminal_tail_receipt,
)


def chain(stages, step, offsets):
    rows = []
    for i, gap in enumerate(offsets):
        rows.append(PipelineLane(stages-step-gap*step, 10+i, 7+i, state=i+1, branch=i+1,
            parent_branch=i if i else 0, origin_stage=step-1,
            first_token=8+i, context=tuple(range(7, 8+i))))
    rows[0].q1_block = NS(nodes=tuple(NS(token=7+i, prediction=8+i) for i in range(3)))
    return rows


def test_snapshot_hint_respects_cache_birth_budget_and_live_row_headroom():
    assert cohort_snapshot_redundant(path_length=6, births=6, live_rows=30, maximum_rows=168)
    assert not cohort_snapshot_redundant(path_length=8, births=6, live_rows=30, maximum_rows=168)
    assert not cohort_snapshot_redundant(path_length=6, births=6, live_rows=160, maximum_rows=168)


@pytest.mark.parametrize('stages,step', [(8, 1), (12, 2), (18, 3)])
def test_frontier_plan_never_calls_extra_accepted_tokens_global_progress(stages,step):
    rows = chain(stages,step,[0,1,2,3])
    plan = frontier_block_plan(rows[0], rows, stages=stages, step_size=step,
        proposal_stage=step-1, second_stage=step-1, limit=40, tail_budget=0)
    assert not plan['allow']
    assert plan['reason'] == 'unchanged_frontier'
    assert plan['preserved_stage'] == rows[3].stage


@pytest.mark.parametrize('stages,step', [(8, 1), (12, 2), (18, 3)])
def test_output_tail_can_still_admit_a_real_deadline_opportunity(stages,step):
    rows = chain(stages,step,[0,1,2])
    plan = frontier_block_plan(rows[0], rows, stages=stages, step_size=step,
        proposal_stage=step-1, second_stage=step-1, limit=13, tail_budget=0)
    assert plan['allow']
    assert plan['saved_cycles'] == 1
    assert plan['ordinary_deadline_cycles'] == 3
    assert [row.stage for row in rows] == [stages-step-i*step for i in range(3)]


def test_same_stage_terminal_cohort_has_no_lead_and_expensive_target_cancels_gap():
    for gaps, timing in [([0,0,0], 0.0), ([0,1,2], 0.03)]:
        rows=chain(32,1,gaps)
        plan=frontier_block_plan(rows[0], rows, stages=32, step_size=1,
            proposal_stage=0, second_stage=15, limit=13, tail_budget=0,
            verification_seconds=timing, cycle_seconds=.01)
        assert not plan['allow']
        assert plan['reason'] == 'no_tail_lead'


def test_wrong_context_and_stale_ancestry_do_not_supply_live_path():
    for mutate in ('context','parent'):
        rows=chain(32,1,[0,1,2])
        if mutate=='context':rows[1].context=(99,8)
        else:rows[1].parent_branch=999
        plan=frontier_block_plan(rows[0],rows,stages=32,step_size=1,
            proposal_stage=0,second_stage=15,limit=13,tail_budget=0)
        assert plan['reason']=='missing_live_path' and not plan['allow']


def terminal_fixture():
    rows = chain(32,1,[0,1,2,3,3])
    root, tails = rows[0], rows[3:]
    records = []
    for role, stage in [('core', i) for i in range(28,32)] + [('post',31)]:
        slots=(100+stage*2,101+stage*2)
        shadow=NS(seq_len=18,owned_kv_slots=list(slots))
        records.append((role,stage,999,shadow,16,slots,0))
    options=dict(limit=15,prefill_len=3,stages=32,endpoints=(0,15,31),
                 progress=(28,28),records=records)
    return root,tails,options


def test_terminal_receipt_checks_finals_without_mutating_hidden_kv_or_lane_progress():
    root,tails,options=terminal_fixture()
    receipt=terminal_tail_receipt(root,root.q1_block.nodes,3,10,tails,(11,12),**options)
    assert [(row.index,pred) for row,pred in receipt]==[(13,11),(14,12)]
    assert [row.stage for row in tails]==[28,28]
    assert [row.parent_branch for row in tails]==[3,4]
    assert all(len(record[3].owned_kv_slots)==2 for record in options['records'])


@pytest.mark.parametrize('failure',['parent_final','role_missing','owned_slot','context','nonterminal'])
def test_terminal_receipt_rejects_incomplete_or_noncausal_endings(failure):
    root,tails,options=terminal_fixture()
    predictions=(11,12)
    if failure=='parent_final':predictions=(99,12)
    elif failure=='role_missing':options['records'].pop()
    elif failure=='owned_slot':options['records'][0][3].owned_kv_slots.clear()
    elif failure=='context':tails[0].context=(7,8,0,10)
    elif failure=='nonterminal':options['limit']=16
    assert terminal_tail_receipt(root,root.q1_block.nodes,3,10,tails,predictions,**options) is None
