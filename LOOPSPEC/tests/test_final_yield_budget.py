from types import SimpleNamespace

import pytest

from sglang_recurrent.loopspec.final_yield_budget import FinalYieldTreeBudget
from sglang_recurrent.loopspec.tree_survival import TreeSurvivalLedger


def cohort(final, width=8, outcome='complete'):
    return SimpleNamespace(width=width, final_nodes=final, outcome=outcome)


def test_delayed_final_conversion_not_local_acceptance_controls_work():
    policy = FinalYieldTreeBudget(8, (4, 8))
    assert policy.budget(8) == 8
    for _ in range(6):
        policy.settled(cohort(1))
    assert policy.budget(8) == 4
    assert policy.metrics()['q1_tree_final_yield_proposal_rows_avoided'] == 4


def test_censor_small_width_and_other_controller_do_not_poison_full_window():
    policy = FinalYieldTreeBudget(8, (4, 8), warmup=1)
    policy.settled(cohort(0, outcome='censored'))
    policy.settled(cohort(0, width=4))
    assert policy.budget(8) == 8
    policy.settled(cohort(0, outcome='ancestor_lost'))
    assert policy.budget(2) == 2
    assert policy.budget(8) == 4


def test_periodic_full_probe_can_recover_deeper_budget():
    policy = FinalYieldTreeBudget(8, (4, 8), warmup=1, window=1, probe_interval=3)
    policy.settled(cohort(1))
    assert [policy.budget(8) for _ in range(3)] == [4, 4, 8]
    policy.settled(cohort(4))
    assert policy.budget(8) == 8


def test_ledger_observes_only_final_settlement_and_closes_once():
    policy = FinalYieldTreeBudget(8, (4, 8), warmup=1)
    ledger = TreeSurvivalLedger(on_settled=policy.settled)
    root = SimpleNamespace(branch=1, context=(10, 20), token=20)
    ledger.add(root, (20, 30), 8, {}, next_token=40)
    assert not policy.window
    ledger.committed(root, 31)
    assert list(policy.window) == [0]  # root survives, guessed child does not.
    ledger.close()
    assert policy.counts['settled'] == 1


def test_captured_buckets_mandatory():
    with pytest.raises(ValueError, match='captured'):
        FinalYieldTreeBudget(8, (8,))
