from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.tree_survival import ancestor_evidence, root_candidate_score


def row(branch, context, parent=None, stage=0, first=None, second=None, origin=3):
    return NS(branch=branch, context=tuple(context), index=len(context), token=context[-1],
              parent_branch=parent, stage=stage, first_token=first, second_token=second,
              origin_stage=origin, state=None, prefetched_q1=None, pending_q1_tree_max_accept=0)


def score(child, parent, stochastic, committed_length=1, committed_context=(10,)):
    return root_candidate_score(child, {parent.branch: parent}, second_stage=15,
        proposal_stage=3, final_stage=31, committed_length=committed_length,
        committed_context=committed_context, policy='reliable',
        stochastic_proposals=stochastic)


def test_residual_q2_must_not_outrank_sampled_q1():
    parent = row(1, (10,), stage=16, first=11, second=20)
    q1 = row(2, (10, 11), 1)
    q2 = row(3, (10, 20), 1, origin=15)
    assert score(q2, parent, False)[0] < score(q1, parent, False)[0]
    assert score(q1, parent, True)[0] < score(q2, parent, True)[0]
    assert score(q1, parent, True)[1]['agreeing'] == 1
    assert score(q2, parent, True)[1]['conflicting'] == 1
    assert parent.stage == 16 and parent.first_token == 11 and parent.second_token == 20


@pytest.mark.parametrize('S,K', [(4, 1), (16, 2), (24, 3), (32, 4), (64, 8)])
def test_q1_evidence_available_before_q2_for_arbitrary_schedule(S, K):
    parent = row(1, (10,), stage=K, first=11)
    child = row(2, (10, 11), 1, origin=K-1)
    assert ancestor_evidence(child, {1: parent}, S//2-1,
        proposal_stage=K-1)['agreeing'] == 1
    assert ancestor_evidence(child, {1: parent}, S//2-1)['unknown'] == 1
    parent.stage = K-1
    assert ancestor_evidence(child, {1: parent}, S//2-1,
        proposal_stage=K-1)['unknown'] == 1


def test_final_selected_root_and_full_prefix_authority_unchanged():
    parent = row(1, (10,), stage=32, first=11, second=20)
    child = row(2, (10, 99), 1, origin=31)
    assert score(child, parent, True, 2, (10, 99))[1]['committed_edges'] == 1
    assert score(child, parent, True, 2, (10, 20)) is None
    child.context = (33, 99)
    with pytest.raises(RuntimeError, match='context mismatch'):
        ancestor_evidence(child, {1: parent}, 15, proposal_stage=3)
