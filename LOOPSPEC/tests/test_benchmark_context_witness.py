import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from benchmark_raven_context_witness import FLAG, arms


def test_arms_change_only_witness_policy_and_keep_no_rollout_best_graphs():
    specs = arms(timing_only=True)
    baseline, control, *variants = specs
    assert baseline['arm'] == 'loopspec' and control['nodes'] == 8 and control['depth'] == 6
    assert control['K'] == 8
    for variant in variants:
        assert {key: value for key, value in variant.items() if key not in ('name', 'env')} == {
            key: value for key, value in control.items() if key not in ('name', 'env')}
        assert {key: value for key, value in variant['env'].items() if key != FLAG} == {
            key: value for key, value in control['env'].items() if key != FLAG}
        assert variant['env']['LOOPSPEC_Q1_TREE_NATIVE_TAIL_STEPS'] == '0'
        assert variant['env']['LOOPSPEC_Q1_TREE_BONUS_PROBE'] == '0'
        assert variant['env']['LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS'] == '1,4,8'
        assert variant['env']['LOOPSPEC_Q1_TREE_STRUCTURE_LEDGER'] == '0'
