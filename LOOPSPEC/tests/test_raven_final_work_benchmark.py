import importlib.util
from pathlib import Path
import sys
import json
from collections import Counter

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('final_work_benchmark', SCRIPTS/'benchmark_raven_final_work.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_raven_llama_raw_base_template_and_real_eos():
    model = module.REPO/'models/Raven-Llama-3.2'
    rows = module.make_manifest(model)
    assert len(rows) == 4
    assert all(r['input_ids'][0] == 128000 and r['eos_token_ids'] == [128001] for r in rows)
    assert all(r['template_variant'] == 'base_raw_completion_with_tokenizer_BOS' for r in rows)


def test_huginn_preserves_model_owned_end_turn():
    rows = module.make_manifest(module.REPO/'models/huginn-0125')
    assert all(r['eos_token_ids'] == [65505, 65508] for r in rows)
    assert all(r['template_variant'] == 'official_exact' for r in rows)


def test_ab_keeps_same_graph_arena_and_target_depth():
    model = module.REPO/'models/Raven-Llama-3.2'
    arms = module.specs(model)
    off, cap = arms[-2:]
    assert off['env']['LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS'] == '1,4,8'
    assert off['K'] == cap['K'] == 8 and off['nodes'] == cap['nodes'] == 8
    assert off['depth'] == cap['depth'] == 6
    assert {k:v for k,v in off['env'].items() if k != module.FLAG} == {k:v for k,v in cap['env'].items() if k != module.FLAG}
    assert all(arm['model_path'] == str(model) for arm in arms)


def test_olmo_uses_huginn_best_core_row_policy_not_a_tree_only_profile():
    huginn = module.specs(module.REPO/'models/huginn-0125')
    olmo = module.specs(module.REPO/'models/Recurrent-OLMo-2-0425-train-recurrence-32')
    for a, b in zip(huginn, olmo, strict=True):
        assert a['preset_name'] == b['preset_name']
        assert a['preset_sha256'] == b['preset_sha256']
        assert a['env'] == b['env']
        for key in ('K', 'second', 'nodes', 'depth', 'gate', 'warmup', 'block_min'):
            assert a[key] == b[key]
    env = olmo[-2]['env']
    for key in ('LOOPSPEC_RAVEN_ORDINARY_CORE_K', 'LOOPSPEC_RAVEN_ORDINARY_K_CARRY',
                'LOOPSPEC_RAVEN_JOINT_Q1_K', 'LOOPSPEC_RAVEN_JOINT_Q1_POST',
                'LOOPSPEC_RAVEN_Q1_SIBLING_REUSE', 'LOOPSPEC_RAVEN_Q1_SIBLING_CAUSAL',
                'LOOPSPEC_RAVEN_FUSED_ROPE', 'LOOPSPEC_RAVEN_FUSED_RMS',
                'LOOPSPEC_RAVEN_TWO_SOURCE_ADAPTER'):
        assert env[key] == '1'
    assert env['LOOPSPEC_RAVEN_JOINT_Q1_CORE'] == 'joined'
    assert env['LOOPSPEC_RAVEN_ORDINARY_REPAIR_MIN_GAIN'] == '0.0125'
    assert env['LOOPSPEC_RAVEN_ORDINARY_REPAIR_CONTINUATION'] == 'keep'
    assert env['LOOPSPEC_RAVEN_Q1_STATE_REUSE'] == 'off'
    assert env[module.FLAG] == 'off'  # Failed work-capping ablation is not the best preset.
    assert olmo[1]['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR'] == 'off'
    assert olmo[1]['env']['LOOPSPEC_RAVEN_Q1_SIBLING_REUSE'] == '0'


def test_olmo_preset_does_not_fabricate_a_chat_template_or_reuse_huginn_eos():
    rows = module.make_manifest(module.REPO/'models/Recurrent-OLMo-2-0425-train-recurrence-32')
    assert len(rows) == 4
    assert all(r['eos_token_ids'] == [100257] for r in rows)
    assert all(r['template_variant'] == 'base_raw_completion_with_tokenizer_BOS' for r in rows)


def test_best_preset_refuses_to_change_another_models_target_depth(tmp_path):
    from raven_best_preset import best_specs
    (tmp_path/'config.json').write_text(json.dumps(dict(model_type='huginn_raven', mean_recurrence=24)))
    with pytest.raises(ValueError, match='do not override target loops'):
        best_specs(tmp_path)


def test_core_ledger_counts_all_q1_calls_but_never_double_subtracts_cache_or_joined_rows():
    from raven_best_preset import core_work
    m = Counter(recurrent_rows=100, ordinary_core_model_batches=24,
                q1_tree_target_rows=6, q1_total_target_rows=7, q1_total_forward_passes=2,
                joint_core_model_batches_saved=8, q1_sibling_cache_avoided_q1_core_rows=16)
    report = core_work(m, K=8)
    assert report['actual_core_batches'] == 24 + 16 - 8
    assert report['actual_core_row_iterations'] == 100 + 56
    assert report['runtime']['q1_sibling_cache_avoided_q1_core_rows'] == 16
    assert core_work({'decode_tokens': 3}, K=8, autoregressive=True)['actual_core_batches'] == 96


def test_configuration_is_part_of_frozen_source_archive():
    from benchmark_q1_continuous_coverage import source_files
    assert module.PRESET in source_files()


def test_serving_capacity_is_equal_in_all_arms_and_reaches_server_command(tmp_path):
    model = module.REPO/'models/Raven-Llama-3.2'
    arms = module.specs(model, context_length=2048)
    (tmp_path/'raven_prompts.json').write_text(json.dumps(module.make_manifest(model)))
    from benchmark_chat_exploration import build_command
    for arm in arms:
        assert arm['context_length'] == 2048
        command, _, _, _ = build_command(tmp_path, tmp_path/arm['name'], 7,
            'raven_final_work', arm, rounds=1, ids=[0], cap=256)
        assert command[command.index('--context-length')+1] == '2048'


@pytest.mark.parametrize('capacity', (0, -1, True, 2.5))
def test_invalid_serving_capacity_rejected_before_server_launch(tmp_path, capacity):
    model = module.REPO/'models/Raven-Llama-3.2'
    arm = module.specs(model)[0]
    arm['context_length'] = capacity
    (tmp_path/'raven_prompts.json').write_text(json.dumps(module.make_manifest(model)))
    from benchmark_chat_exploration import build_command
    with pytest.raises(ValueError, match='context capacity'):
        build_command(tmp_path, tmp_path/'out', 7, 'raven_final_work', arm,
                      rounds=1, ids=[0], cap=256)
