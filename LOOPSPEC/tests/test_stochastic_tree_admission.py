from types import SimpleNamespace as NS

from sglang_recurrent.loopspec.tree_survival import ancestor_evidence, TreeSurvivalLedger
from sglang_recurrent.loopspec.final_yield_budget import FinalYieldTreeBudget


def test_stochastic_preset_keeps_explicit_sampled_q1_ancestry():
    from benchmark_eight_model_tasks import stochastic_arm
    original = {'arm': 'fusion', 'env': {
        'LOOPSPEC_Q1_TREE_ANCESTOR_GATE': 'q1_consistent',
        'LOOPSPEC_Q1_TREE_STOCHASTIC_ROOT_EVIDENCE': 'q1',
        'LOOPSPEC_OLMO_FUSED_SILU': 'division',
        'LOOPSPEC_OLMO_POST_RESIDUAL': '1',
    }}
    result = stochastic_arm(original, seed=3107)
    assert result['env']['LOOPSPEC_Q1_TREE_ANCESTOR_GATE'] == 'q1_consistent'
    assert result['sampling_overrides']['LOOPSPEC_Q1_TREE_ANCESTOR_GATE'] == 'q1_consistent'
    assert result['env']['LOOPSPEC_OLMO_FUSED_SILU'] == 'division'
    assert result['env']['LOOPSPEC_OLMO_POST_RESIDUAL'] == '1'
    assert result['sampling_seed'] == 3107
    assert 'temperature' not in original


def test_stochastic_preset_disables_legacy_q1_ancestry():
    from benchmark_eight_model_tasks import stochastic_arm
    for evidence in ('legacy', None):
        env = {'LOOPSPEC_Q1_TREE_ANCESTOR_GATE': 'q1_consistent'}
        if evidence is not None:
            env['LOOPSPEC_Q1_TREE_STOCHASTIC_ROOT_EVIDENCE'] = evidence
        result = stochastic_arm({'arm': 'fusion', 'env': env})
        assert result['env']['LOOPSPEC_Q1_TREE_ANCESTOR_GATE'] == 'off'


def test_stochastic_preset_never_keeps_greedy_q2_ancestry():
    from benchmark_eight_model_tasks import stochastic_arm
    for gate in ('q2_consistent', 'q2_confirmed'):
        result = stochastic_arm({'arm': 'fusion', 'env': {
            'LOOPSPEC_Q1_TREE_ANCESTOR_GATE': gate,
            'LOOPSPEC_Q1_TREE_STOCHASTIC_ROOT_EVIDENCE': 'q1',
        }})
        assert result['env']['LOOPSPEC_Q1_TREE_ANCESTOR_GATE'] == 'off'


def test_stochastic_width_cap_only_learns_final_settled_conversion():
    policy = FinalYieldTreeBudget(8, (1, 4, 8), warmup=1)
    ledger = TreeSurvivalLedger(on_settled=policy.settled)
    root = NS(branch=1, context=(10, 11), token=11)
    ledger.add(root, (11, 12, 13), 8, {}, next_token=99)
    assert policy.budget(8) == 8
    ledger.committed(NS(context=(10,)), 99)  # Ancestor lost; q1 acceptance is irrelevant.
    assert policy.budget(8) == 4
    assert root.token == 11 and root.context == (10, 11)


def test_gate_excludes_residual_alternative_only_from_tree_work():
    parent = NS(branch=1, context=(10,), index=1, stage=16,
                first_token=11, second_token=20, parent_branch=None)
    alternate = NS(branch=2, context=(10, 20), token=20, index=2,
                   stage=0, parent_branch=1)
    evidence = ancestor_evidence(alternate, {1: parent}, 15, proposal_stage=3)
    assert evidence['conflicting'] == 1
    assert alternate.stage == 0 and alternate.token == 20
    assert parent.first_token == 11 and parent.second_token == 20


def test_sampled_final_survival_keeps_deeper_tree_open():
    policy = FinalYieldTreeBudget(8, (1, 4, 8), warmup=1)
    ledger = TreeSurvivalLedger(on_settled=policy.settled)
    root = NS(branch=1, context=(10,), token=10)
    ledger.add(root, (10, 11, 12), 8, {}, next_token=99)
    ledger.committed(root, 11)
    ledger.committed(NS(context=(10, 11)), 12)
    ledger.committed(NS(context=(10, 11, 12)), 99)
    assert list(policy.window) == [2]
    assert policy.budget(8) == 8
