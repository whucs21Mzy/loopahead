from pathlib import Path
import sys

import pytest

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'scripts'))
from benchmark_ouro_boundary_repair import specs,boundary_metrics


@pytest.mark.parametrize('model',['Ouro-1.4B-Thinking','Ouro-2.6B-Thinking'])
def test_main_tree_remaining_core_and_operators_fixed_for_boundary_ablation(model):
    arms=specs(REPO/'models'/model)
    base=arms[1]
    assert base['nodes']==8 and base['depth']==6 and base['reserve']==2
    assert base['K']==1 and base['second']==2 and base['gate']==2
    assert base['env']['LOOPSPEC_OURO_NORM_FUSION']=='both'
    native=arms[0]
    for key,value in base['env'].items():
        if key.startswith(('LOOPSPEC_OURO_NORM_','LOOPSPEC_OURO_PROJECTION_')):
            assert native['env'].get(key)==value
    for arm in arms[2:]:
        assert {k:v for k,v in arm.items() if k not in ('env','name')}=={
            k:v for k,v in base.items() if k not in ('env','name')}
        different={k for k,v in arm['env'].items() if v!=base['env'].get(k)}
        expected=set() if arm['name']=='fusion_reference_repeat' else {'LOOPSPEC_OURO_BOUNDARY_REPAIR'}
        if 'costly' in arm['name']:
            expected.add('LOOPSPEC_OURO_BOUNDARY_REPAIR_SCOPE')
        if 'gain05' in arm['name']:
            expected.add('LOOPSPEC_OURO_BOUNDARY_REPAIR_MIN_GAIN')
        assert different==expected
        assert arm['env']['LOOPSPEC_OURO_JOINT_Q1_CORE']=='joined'
        assert arm['env']['LOOPSPEC_OURO_ROOT_REPAIR_ROWS']=='0'
        assert arm['env']['LOOPSPEC_OURO_CONFLICT_PARK']=='off'
        assert arm['env']['LOOPSPEC_OURO_Q1_STATE_REUSE']=='off'
        assert arm['env']['LOOPSPEC_Q1_TREE_BONUS_PROBE']=='0'
        assert arm['env']['LOOPSPEC_Q1_TREE_NATIVE_TAIL_STEPS']=='0'
        assert arm['env']['LOOPSPEC_OURO_FINAL_CRITICAL']=='audit'


def test_only_cpu_ledger_numbers_and_histograms_are_aggregated():
    row=dict(metrics=dict(ordinary_repair_births=2,ordinary_repair_final_used=1,
        ouro_final_critical_wait_cycles=3,ouro_final_critical_records=[dict(index=1)],
        ouro_final_critical_histogram={'selected_stage_2':1},decode_tokens=100))
    result=boundary_metrics([row,row])
    assert result['numeric']==dict(ordinary_repair_births=4,ordinary_repair_final_used=2,
                                   ouro_final_critical_wait_cycles=6)
    assert result['final_histogram']=={'selected_stage_2':2}
