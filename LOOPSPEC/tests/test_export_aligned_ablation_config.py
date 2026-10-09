"""Portable factor exports need no CUDA, checkpoint or private result folder."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from export_aligned_ablation_config import aligned_arms, export_config, input_identity


def fusion():
    return dict(name='fusion_best', arm='fusion', mode='online8', updates='q1',
        nodes=8, depth=6, gate=2, K=1, second=2, context_length=2048,
        env={'LOOPSPEC_OURO_FUSED_SILU': '1'}, model_path='/old/models/Ouro-1.4B')


@pytest.mark.parametrize('ledger', [True, False])
def test_three_ablations_share_an_identical_full_control_and_preserve_budget(ledger):
    source = fusion()
    untouched = json.loads(json.dumps(source))
    groups = aligned_arms(source, ledger=ledger)
    controls = [groups['block'][0], groups['ngram'][0], groups['q1'][-1]]
    normalized = [{k: v for k, v in a.items() if k != 'name'} for a in controls]
    assert normalized[0] == normalized[1] == normalized[2]
    assert source == untouched
    for group in groups.values():
        assert all(a['nodes'] == 8 and a['depth'] == 6 and a['K'] == 1 for a in group)
        assert all(a['env']['LOOPSPEC_Q1_TREE_UPDATE_TIMING_LEDGER'] == str(int(ledger)) for a in group)


def test_each_contrast_differs_by_exactly_its_treatment_flag():
    groups = aligned_arms(fusion())
    for name, flag in [('block', 'LOOPSPEC_Q1_TREE_BLOCK_PIPELINE'),
                       ('ngram', 'LOOPSPEC_Q1_TREE_NGRAM_HISTORY'),
                       ('q1', 'LOOPSPEC_Q1_TREE_LOGIT_UPDATE_TIMING')]:
        normalized = []
        for arm in groups[name]:
            arm = json.loads(json.dumps(arm))
            arm.pop('name')
            arm['env'].pop(flag)
            normalized.append(arm)
        assert all(arm == normalized[0] for arm in normalized)


def cases():
    return [dict(prompt_id=0, input_ids=[1, 5, 9], eos_token_ids=[2], stop=['END'])]


def test_export_status_spec_and_input_hash_without_loading_model(tmp_path):
    source = tmp_path / 'status.json'
    prompts = tmp_path / 'prompts.json'
    target = tmp_path / 'export' / 'arms.json'
    source.write_text(json.dumps(dict(spec=fusion(), state='complete')))
    prompts.write_text(json.dumps(cases()))
    out = export_config(source, target, ledger=False, model_path=tmp_path / 'models/Ouro', inputs=prompts)
    assert out == json.loads(target.read_text())
    assert out['inputs']['sha256'] == hashlib.sha256(prompts.read_bytes()).hexdigest()
    assert out['inputs']['requests'] == 1
    assert out['normal_eos_required'] and out['temperature'] == 0
    for arms in out['experiments'].values():
        assert all(a['model_path'] == str(tmp_path / 'models/Ouro') for a in arms)
    assert json.loads(source.read_text())['spec'] == fusion()
    assert json.loads(prompts.read_text()) == cases()


def test_relocation_does_not_claim_cost_profile_calibration(tmp_path):
    source, target = tmp_path / 'spec.json', tmp_path / 'arms.json'
    source.write_text(json.dumps(fusion()))
    out = export_config(source, target, cost_profile=tmp_path / 'a800_cost.json')
    assert 'does not make a different-device profile valid' in out['cost_profile_note']
    for group in out['experiments'].values():
        assert all(a['env']['LOOPSPEC_RAVEN_TREE_COST_PROFILE'] == str(tmp_path / 'a800_cost.json') for a in group)


def test_existing_export_is_not_overwritten(tmp_path):
    source, target = tmp_path / 'spec.json', tmp_path / 'arms.json'
    source.write_text(json.dumps(fusion()))
    target.write_text('existing user data')
    with pytest.raises(FileExistsError, match='Refuse to overwrite'):
        export_config(source, target)
    assert target.read_text() == 'existing user data'


@pytest.mark.parametrize('change', [dict(temperature=1), dict(q1_only=True), dict(updates='q1,final')])
def test_unsupported_target_or_sampling_policies_fail_before_export(change):
    spec = fusion()
    spec.update(change)
    with pytest.raises(ValueError, match='full-target greedy'):
        aligned_arms(spec)


@pytest.mark.parametrize('field,value', [('input_ids', []), ('eos_token_ids', []),
    ('input_ids', [True]), ('eos_token_ids', [-1]), ('prompt_id', 2)])
def test_invalid_or_reindexed_prompts_fail_without_writing_export(tmp_path, field, value):
    data = cases()
    data[0][field] = value
    path = tmp_path / 'prompts.json'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        input_identity(path)
