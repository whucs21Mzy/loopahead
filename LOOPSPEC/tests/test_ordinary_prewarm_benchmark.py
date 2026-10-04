import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from benchmark_ordinary_prewarm import arms, FLAG
from benchmark_chat_exploration import build_command


@pytest.mark.parametrize('second',[None,16,24])
def test_selective_prewarm_keeps_same_total_rows_tree_schedule_and_actual_q2(second,tmp_path):
    specs=arms(second)
    (tmp_path/'raven_prompts.json').write_text('[{"eos_token_ids":[65505]}]')
    for spec in specs:
        command,env,_,_=build_command(tmp_path,tmp_path/spec['name'],8,
            'raven_pipeline_depth',spec,rounds=1,ids=[2],cap=384)
        assert spec['K']==8 and spec['schedule']['pipeline_levels']==4
        assert spec['schedule']['q2_loop']==second
        assert ('--q1-only' in command)==(second is None)
        assert '--respect-eos' in command
        if spec['arm']=='fusion':
            assert (spec['nodes'],spec['depth'],spec['gate'])==(8,6,2)
        if 'critical' in spec['name']:
            assert env[FLAG]=='top2_critical'
            assert env['LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES']=='4'
            assert env['LOOPSPEC_RAVEN_ORDINARY_REPAIR_SPAN']=='2'
            assert env['LOOPSPEC_RAVEN_ORDINARY_REPAIR_MIN_GAIN'] in ('0.025','0.05','0.10')
    assert specs[2]['env'][FLAG]=='top2' and specs[2]['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_SPAN']=='1'
