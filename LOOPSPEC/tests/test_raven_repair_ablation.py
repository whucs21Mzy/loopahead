import json
from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
from benchmark_raven_repair_ablation import specs, totals
from raven_best_preset import REPO,best_specs,load_preset


@pytest.mark.parametrize('name,preset', [
    ('Raven-Llama-3.2','raven_huginn_best.json'),
    ('Recurrent-TinyLlama-3T-train-recurrence-32','raven_tinyllama_s32_k8.json')])
def test_ablation_keeps_tree_target_numeric_kernels_and_ordinary_wavefront(name,preset):
    arms = specs(REPO/'models'/name,preset=REPO/'configs'/preset,context_length=2048)
    control = arms[1]
    changes = {
        'fusion_repair_leaves2':{'LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES'},
        'fusion_repair_gain05':{'LOOPSPEC_RAVEN_ORDINARY_REPAIR_MIN_GAIN'},
        'fusion_repair_off':{'LOOPSPEC_RAVEN_ORDINARY_REPAIR',
            'LOOPSPEC_RAVEN_ORDINARY_REPAIR_CONTINUATION',
            'LOOPSPEC_RAVEN_ORDINARY_REPAIR_EARLY_SUCCESSORS',
            'LOOPSPEC_RAVEN_Q1_SIBLING_REUSE'},
        'fusion_reference_repeat':set()}
    for arm in arms[2:]:
        assert {k:v for k,v in arm.items() if k not in ('name','env')} == {
            k:v for k,v in control.items() if k not in ('name','env')}
        assert {k for k in arm['env'] if arm['env'][k] != control['env'].get(k)} == changes[arm['name']]
        assert arm['nodes'] == 8 and arm['depth'] == 6 and arm['gate'] == 2
        assert arm['K'] == 8 and arm['second'] == 16
        assert arm['env']['LOOPSPEC_RAVEN_JOINT_Q1_CORE'] == 'joined'
        assert arm['env']['LOOPSPEC_RAVEN_Q1_FINAL_PREFIX'] == 'committed'
        assert arm['env']['LOOPSPEC_Q1_TREE_COMPUTED_LOGITS'] == 'available'
    off = next(a for a in arms if a['name'] == 'fusion_repair_off')
    assert off['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR'] == 'off'
    assert off['env']['LOOPSPEC_RAVEN_Q1_SIBLING_REUSE'] == '0'


def test_refuses_other_schedules_instead_of_accidentally_overriding_model_defaults():
    with pytest.raises(ValueError,match='S32/K8'):
        specs(REPO/'models/Recurrent-OLMo-2-0425-train-recurrence-32',
              preset=REPO/'configs/raven_olmo_s32_k4.json')


def test_counts_tree_work_once_and_does_not_subtract_gross_cache_avoided_rows():
    row = dict(metrics=dict(decode_tokens=10,decode_seconds=2,pipeline_cycles=8,
        recurrent_rows=256,q1_total_target_rows=8,q1_total_forward_passes=1,
        ordinary_core_model_batches=64,joint_core_model_batches_saved=8,
        q1_sibling_cache_avoided_q1_core_rows=16,q1_tree_calls=1,
        q1_tree_survival_final_nonroot_nodes=2))
    result = totals([row],K=8,S=32)
    assert result['tok_s'] == 5
    assert result['actual_core_row_iterations'] == 320
    assert result['actual_core_batches'] == 64
    assert result['core_rows_per_token'] == 32
    assert result['final_nonroot_per_tree'] == 2
    assert result['repair']['q1_sibling_cache_avoided_q1_core_rows'] == 16


@pytest.mark.parametrize('model,original,lean',[
    ('Raven-Llama-3.2','raven_huginn_best.json','raven_llama_repair_lean.json'),
    ('Recurrent-TinyLlama-3T-train-recurrence-32','raven_tinyllama_s32_k8.json',
     'raven_tinyllama_repair_lean.json')])
def test_explicit_lean_profiles_match_measured_off_arm_without_changing_shared_default(model,original,lean):
    original_path,lean_path=REPO/'configs'/original,REPO/'configs'/lean
    control=best_specs(REPO/'models'/model,preset=original_path)[1]
    from benchmark_raven_final_work import specs as final_specs
    candidate=next(s for s in final_specs(REPO/'models'/model,preset=lean_path)
                   if s['name']=='fusion_off')
    expected=next(s for s in specs(REPO/'models'/model,preset=original_path)
                  if s['name']=='fusion_repair_off')
    assert candidate['env']==expected['env']
    assert control['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR']=='top2_critical'
    assert candidate['K']==control['K']==8 and candidate['second']==control['second']==16
    assert candidate['nodes']==control['nodes']==8 and candidate['depth']==control['depth']==6
    assert candidate['updates']==control['updates']=='q1'
    from benchmark_q1_continuous_coverage import source_files
    assert set(load_preset(lean_path)[2]) <= set(source_files())
