import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from benchmark_ordinary_block_repair import arms, FLAG
from benchmark_chat_exploration import build_command


@pytest.mark.parametrize('second',[None,16,24])
def test_block_repair_ablation_keeps_normal_eos_fixed_tree_and_total_budget(second,tmp_path):
    specs=arms(second)
    (tmp_path/'raven_prompts.json').write_text('[{"eos_token_ids":[65505]}]')
    for spec in specs:
        command,env,_,_=build_command(tmp_path,tmp_path/spec['name'],8,
            'raven_pipeline_depth',spec,rounds=1,ids=[2],cap=384)
        assert spec['schedule']['q2_loop']==second
        assert '--respect-eos' in command and ('--q1-only' in command)==(second is None)
        if spec['arm']=='fusion':
            assert (spec['nodes'],spec['depth'],spec['gate'])==(8,6,2)
        if spec['name'].startswith('block_'):
            assert env[FLAG]=='block_critical' and env['LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES']=='4'
            assert env['LOOPSPEC_RAVEN_ORDINARY_REPAIR_RANK'] in ('2','3')
    control=next(s for s in specs if s['name']=='repair_selective_default')
    assert control['env'][FLAG]=='top2_critical'
    assert float(control['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_MIN_GAIN'])==(.10 if second is None else .025)
