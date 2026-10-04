from types import SimpleNamespace as NS
from collections import Counter

import pytest

from sglang_recurrent.loopspec.repair_boundary import RepairBoundary
from sglang_recurrent.loopspec.ordinary_repair import OrdinaryRepairPolicy
from test_ordinary_repair import parent,leaf


@pytest.mark.parametrize('support,ranking,kept',[
    (2,(6,7,8,9),True),(2,(6,8,7,9),False),
    (4,(6,8,7,9),True),(4,(6,8,9,10),False),
    (2,(),False)])
def test_q2_support_is_only_a_work_gate_after_real_state_transfer(support,ranking,kept):
    p=OrdinaryRepairPolicy(step_size=8,stages=32,second_loop=16,
        mode='top2_critical',span=2,early_successors='spare',continuation='keep',
        boundary='aligned',boundary_q2_support=support)
    owner=parent(stage=16,q2_topk=ranking)
    head=leaf(stage=16,state=100,first_token=11,q1_repair_computed_causal=True)
    p.born(head);p.boundary.observe_tree(owner,NS(tokens=(owner.token,)))
    before=(head.stage,head.state,head.context)
    p.observe_q2(owner,6,[owner,head])
    assert head.q1_repair_parked is not kept
    assert (head.stage,head.state,head.context)==before
    assert head.q1_repair_dormant  # q2 evidence never authorises acceptance.
    p.retain([])
    c=p.metrics()
    assert c['ordinary_repair_boundary_aligned_preserved']==int(kept)
    assert c['ordinary_repair_boundary_aligned_pruned']==int(kept)


@pytest.mark.parametrize('support',[-1,1,3,5])
def test_invalid_support_width_fails_before_model_launch(support):
    with pytest.raises(ValueError,match='support'):
        RepairBoundary('aligned',q2_support=support)


def test_supported_q2_rank_cannot_licence_a_cold_or_nonmatching_input():
    boundary=RepairBoundary('aligned',q2_support=2)
    owner=parent(stage=16,q2_topk=(6,7))
    boundary.observe_tree(owner,NS(tokens=(owner.token,)))
    cold=leaf(stage=16,state=100,first_token=11,q1_repair_computed_causal=False)
    assert not boundary.keep_aligned(owner,cold,stages=32)
    cold.q1_repair_computed_causal=True
    cold.context=(999,7)
    assert not boundary.keep_aligned(owner,cold,stages=32)


def test_readback_only_q2_does_not_publish_or_merge_automaton_evidence():
    from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor

    executor = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
    executor.echo_ordinary_q2_topk = False
    executor._repair_q2_readback = True
    executor._ordinary_repair = NS(counts=Counter())

    def forbidden(*args, **kwargs):
        raise AssertionError('q2 work gate must not update q1 evidence')

    executor.extend_q1_tree_overlay = forbidden
    executor._publish_computed_q1 = forbidden
    lane = NS(q1_topk=(6, 7, 8, 9), q2_topk=(),
              q1_tree_logit_overlay=(((1, 2, 3), (6, 7, 8, 9)),))
    before = lane.q1_topk, lane.q1_tree_logit_overlay
    # Native argmax and top-k may have different tie ordering: do not rewrite
    # the actual decision from a ranking used only for scheduling.
    decision = (6, 7, 6, 20, 21)
    executor._record_endpoint_topk(lane, 'q2', decision)
    assert lane.q2_topk == (7, 6, 20, 21)
    assert (lane.q1_topk, lane.q1_tree_logit_overlay) == before
    assert decision[0] == 6
    assert executor._ordinary_repair.counts == Counter(q2_readback_rows=1)
