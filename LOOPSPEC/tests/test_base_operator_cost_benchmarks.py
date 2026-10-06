import importlib
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
REPO = Path(__file__).parents[1]


@pytest.mark.parametrize('name', ['Ouro-1.4B', 'Ouro-2.6B'])
def test_base_operator_transfer_does_not_change_budget_math_or_template(name):
    bench = importlib.import_module('benchmark_ouro_base_operators')
    arms = {s['name']: s for s in bench.specs(REPO / 'models' / name)}
    for s in (s for s in arms.values() if s['arm'] == 'fusion'):
        assert (s['K'], s['second'], s['nodes'], s['depth'], s['gate']) == (1, 2, 8, 6, 2)
        assert s['updates'] == 'q1'
        assert s['env']['LOOPSPEC_OURO_JOINT_Q1_CORE'] == 'joined'
        assert s['env']['LOOPSPEC_Q1_TREE_BONUS_PROBE'] == '0'
    for s in (arms['fusion_norm_qkv64_narrow'], arms['loopspec_norm_qkv']):
        assert s['env']['LOOPSPEC_OURO_NORM_FUSION'] == 'both'
        assert s['env']['LOOPSPEC_OURO_PROJECTION_KERNEL'] == 'qkv'
        assert s['env']['LOOPSPEC_OURO_PROJECTION_BLOCK_COLS'] == '64'
        assert s['env']['LOOPSPEC_OURO_PROJECTION_MAX_ROWS'] == '16'
    assert arms['fusion_reference_repeat']['env'] == arms['fusion_reference']['env']
    best = '1' if name == 'Ouro-1.4B' else '0'
    assert arms['fusion_reference']['env']['LOOPSPEC_Q1_TREE_Q1_PRIORITY'] == best


@pytest.mark.parametrize('policy,backoff,breadth,priority', [
    ('cover', '1', '4', '1'), ('b2', '2', '2', '0')])
def test_operator_screen_can_repeat_original_control_without_switching_tree(policy,backoff,breadth,priority):
    bench = importlib.import_module('benchmark_ouro_base_operators')
    arms = bench.specs(REPO / 'models' / 'Ouro-2.6B', tree_policy=policy)
    for s in arms:
        if s['arm'] != 'fusion':continue
        assert s['env']['LOOPSPEC_Q1_TREE_SUFFIX_BACKOFF'] == backoff
        assert s['env']['LOOPSPEC_Q1_TREE_EXPANSION_BREADTH'] == breadth
        assert s['env']['LOOPSPEC_Q1_TREE_Q1_PRIORITY'] == priority


@pytest.mark.parametrize('preset,k,gate,repair', [
    ('raven_huginn_best.json', 8, 2, 'top2_critical'),
    ('raven_olmo_s32_k4.json', 4, 3, 'off')])
def test_cost_gate_preserves_each_models_actual_schedule_and_extra_repair_scope(preset,k,gate,repair,tmp_path):
    bench = importlib.import_module('benchmark_raven_tree_cost')
    model = 'huginn-0125' if k == 8 else 'Recurrent-OLMo-2-0425-train-recurrence-32'
    arms = bench.specs(REPO / 'models' / model, preset=REPO / 'configs' / preset, profile=tmp_path)
    for s in arms:
        assert (s['K'], s['second']) == (k, 16)
        if s['arm'] == 'fusion':
            assert (s['nodes'], s['depth'], s['gate']) == (8, 6, gate)
            assert s['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR'] == repair
    assert next(s for s in arms if s['name'] == 'fusion_cost_net')['env']['LOOPSPEC_RAVEN_TREE_COST_ADMISSION'] == 'net'
