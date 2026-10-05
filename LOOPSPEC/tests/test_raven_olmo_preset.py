import importlib.util
import json
from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from raven_best_preset import best_specs, load_preset, PRESET, REPO

OLMO_PRESET = REPO/'configs/raven_olmo_s32_k4.json'
MODEL = REPO/'models/Recurrent-OLMo-2-0425-train-recurrence-32'


def test_explicit_olmo_profile_keeps_graphs_target_and_shared_huginn_defaults():
    native, fusion = best_specs(MODEL, preset=OLMO_PRESET)
    assert native['K'] == fusion['K'] == 4 and native['second'] == fusion['second'] == 16
    assert fusion['nodes'] == 8 and fusion['depth'] == 6 and fusion['gate'] == 3
    assert fusion['warmup'] == 32 and fusion['updates'] == 'q1'
    for name in ('LOOPSPEC_RAVEN_ORDINARY_CORE_K', 'LOOPSPEC_RAVEN_ORDINARY_K_CARRY',
                 'LOOPSPEC_RAVEN_JOINT_Q1_K', 'LOOPSPEC_RAVEN_JOINT_Q1_POST',
                 'LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE'):
        assert fusion['env'][name] == '1'
    for arm in (native, fusion):
        assert arm['env']['LOOPSPEC_OLMO_QK_ROPE'] == '1'
        assert arm['env']['LOOPSPEC_RAVEN_Q1_FINAL_PREFIX'] == 'off'
    assert fusion['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR'] == 'off'
    assert fusion['env']['LOOPSPEC_RAVEN_Q1_SIBLING_REUSE'] == '0'
    assert fusion['env']['LOOPSPEC_RAVEN_JOINT_Q1_K_MAX_NORMAL'] == '16'
    assert json.loads((MODEL/'config.json').read_text())['mean_recurrence'] == 32
    # Existing commands do NOT silently change K or a different model's q1 readout.
    shared = best_specs(REPO/'models/huginn-0125')[1]
    assert shared['K'] == 8 and shared['env']['LOOPSPEC_RAVEN_Q1_FINAL_PREFIX'] == 'committed'


def test_olmo_profile_refuses_other_trained_block_layouts():
    for name in ('huginn-0125', 'Raven-Llama-3.2'):
        with pytest.raises(ValueError, match='olmo_post'):
            best_specs(REPO/'models'/name, preset=OLMO_PRESET)


def test_overlay_fingerprint_includes_base_and_rejects_unsafe_inheritance(tmp_path):
    base = json.loads(PRESET.read_text())
    parent = tmp_path/'base.json'
    child = tmp_path/'child.json'
    parent.write_text(json.dumps(base))
    child.write_text(json.dumps({'extends': 'base.json', 'name': 'test', 'spec': {'K': 4}}))
    profile, before, sources = load_preset(child)
    assert sources == (parent, child) and profile['spec']['K'] == 4
    assert profile['common_env'] == base['common_env']
    base['common_env']['LOOPSPEC_RAVEN_FUSED_ROPE'] = '0'
    parent.write_text(json.dumps(base))
    assert load_preset(child)[1] != before
    for target in ('child.json', '../base.json', 'base.txt'):
        child.write_text(json.dumps({'extends': target}))
        with pytest.raises(ValueError, match='preset extends'):
            load_preset(child)


def test_named_olmo_profile_matches_frozen_fastest_serving_policy():
    from benchmark_raven_core_efficiency import specs
    expected = next(s for s in specs(MODEL) if s['name'] == 'fusion_K4_native_prefix')
    actual = best_specs(MODEL, preset=OLMO_PRESET)[1]
    ignored = {'name', 'preset_name', 'preset_sha256', 'context_length', 'env'}
    assert {k: v for k, v in actual.items() if k not in ignored} == {
        k: v for k, v in expected.items() if k not in ignored}
    assert actual['env']['LOOPSPEC_OLMO_QK_ROPE'] == '1'
    assert actual['env']['LOOPSPEC_OLMO_QK_NORM_DISPATCH'] == '1'
    ignored_env = {'LOOPSPEC_OLMO_QK_ROPE', 'LOOPSPEC_OLMO_QK_NORM_DISPATCH'}
    assert {k: v for k, v in actual['env'].items() if k not in ignored_env} == {
        k: v for k, v in expected['env'].items() if k not in ignored_env}


def test_final_work_runner_accepts_explicit_profile_and_archives_both_sources():
    spec = importlib.util.spec_from_file_location('olmo_final_work', SCRIPTS/'benchmark_raven_final_work.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    arms = module.specs(MODEL, preset=OLMO_PRESET, context_length=2048)
    assert all(a['K'] == 4 and a['env']['LOOPSPEC_OLMO_QK_ROPE'] == '1' for a in arms)
    from benchmark_q1_continuous_coverage import source_files
    _, _, sources = load_preset(OLMO_PRESET)
    assert set(sources) <= set(source_files())
