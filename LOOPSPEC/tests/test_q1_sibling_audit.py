from types import SimpleNamespace as NS
import pytest
from sglang_recurrent.loopspec.q1_sibling_audit import Q1SiblingOpportunityAudit


def lane(branch=10, index=5, context=(7, 8, 9), first_token=20):
    return NS(branch=branch, index=index, context=context, token=context[-1],
              first_token=first_token)


def tree():
    return NS(tokens=(9, 20, 21, 30, 31, 40),
              paths=((0, 1, 3), (0, 1, 4), (0, 2, 5)))


def registered(**kwargs):
    audit = Q1SiblingOpportunityAudit(**kwargs)
    assert audit.register_tree(lane(), tree(), (0, 1, 3),
                               computed_nodes=range(6), cycle=1) == 2
    return audit


def test_only_direct_computed_siblings_not_offpath_grandchildren():
    a = registered()
    assert a.observe(lane(), 'q2', 21, cycle=2, parents={10: None})
    assert not a.observe(lane(), 'q2', 40, cycle=2, parents={10: None})
    child = lane(11, 6, (7, 8, 9, 20), 30)
    assert a.observe(child, 'q2', 31, cycle=2, parents={11: 10, 10: None})
    assert a.counts['q2_hits'] == 2
    a = Q1SiblingOpportunityAudit()
    assert a.register_tree(lane(), tree(), (0, 1, 3),
                           computed_nodes=(0, 1, 3, 4), cycle=1) == 1
    assert not a.observe(lane(), 'q2', 21, cycle=2, parents={10: None})


def test_main_q1_agreement_is_not_an_opportunity():
    a = registered()
    assert not a.observe(lane(), 'q2', 20, cycle=2, parents={10: None})
    assert a.counts['q2_already_q1'] == 1
    assert a.counts['q2_corrections'] == 0
    assert not a.q2_hits


def test_truncated_accepted_path_does_not_make_primary_child_an_opportunity():
    a = Q1SiblingOpportunityAudit()
    a.register_tree(lane(), tree(), (0,), computed_nodes=range(6), cycle=1)
    assert any(20 in row.tokens for row in a.rows.values())
    assert not a.observe(lane(), 'q2', 20, cycle=2, parents={10: None})
    assert a.counts['q2_already_q1'] == 1
    assert not a.q2_hits


def test_full_identity_and_tree_ancestry_required():
    a = registered()
    assert not a.observe(lane(context=(0, 8, 9)), 'q2', 21, cycle=2, parents={10: None})
    assert not a.observe(lane(branch=99), 'q2', 21, cycle=2, parents={99: None})
    assert not a.observe(lane(index=20), 'q2', 21, cycle=2, parents={10: None})
    assert a.counts['q2_identity_mismatch'] == 2
    assert a.counts['q2_no_row'] == 1


@pytest.mark.parametrize('prediction,selected', [(21, True), (20, False), (22, False)])
def test_q2_opportunity_followed_by_actual_ordered_final(prediction, selected):
    a = registered()
    assert a.observe(lane(), 'q2', 21, cycle=2, parents={10: None})
    a.observe(lane(), 'final', prediction, cycle=4, parents={10: None})
    assert a.counts['q2_hit_final_selected'] == int(selected)
    assert a.counts['q2_hit_final_rejected'] == int(not selected)
    assert a.counts['q2_hit_final_age_cycles'] == 2
    assert not a.q2_hits


def test_bounds_and_ttl_apply_to_rows_and_unresolved_receipts():
    a = registered(capacity=1, max_age_cycles=2)
    assert len(a.rows) == 1 and a.counts['evicted_rows'] == 1
    child = lane(11, 6, (7, 8, 9, 20), 30)
    assert a.observe(child, 'q2', 31, cycle=3, parents={11: 10, 10: None})
    assert not a.observe(child, 'final', 31, cycle=6, parents={11: 10, 10: None})
    assert a.counts['expired_rows'] == 1
    assert a.counts['q2_hit_unresolved_expired'] == 1
    assert a.metrics()['q1_tree_sibling_pending_rows'] == 0


def test_malformed_computation_and_cycles_rejected():
    a = Q1SiblingOpportunityAudit()
    with pytest.raises(ValueError, match='computed/accepted'):
        a.register_tree(lane(), tree(), (0, 1, 3), computed_nodes=(0, 1), cycle=1)
    with pytest.raises(ValueError, match='computed/accepted'):
        a.register_tree(lane(), tree(), (0, 3), computed_nodes=range(6), cycle=1)
    a = registered()
    with pytest.raises(ValueError, match='cyclic'):
        a.observe(lane(), 'q2', 21, cycle=2, parents={10: 10})
    with pytest.raises(ValueError, match='endpoint'):
        a.observe(lane(), 'q1', 21, cycle=2, parents={10: None})


def test_register_and_observe_do_not_mutate_lanes_or_tree():
    a, item, t = Q1SiblingOpportunityAudit(), lane(), tree()
    before = dict(vars(item)), dict(vars(t))
    a.register_tree(item, t, (0, 1, 3), computed_nodes=range(6), cycle=1)
    a.observe(item, 'q2', 21, cycle=2, parents={10: None})
    assert (vars(item), vars(t)) == before


def test_pruned_q2_receipt_cannot_be_finalized_by_same_context_sibling():
    a = registered()
    assert a.observe(lane(), 'q2', 21, cycle=2, parents={10: None})
    a.observe(lane(branch=99), 'final', 21, cycle=3, parents={99: None})
    assert a.counts['q2_hit_final_selected'] == 0
    assert len(a.q2_hits) == 1
