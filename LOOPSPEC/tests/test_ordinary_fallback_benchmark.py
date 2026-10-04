import sys
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from benchmark_ordinary_fallback import arms, FLAG
from benchmark_chat_exploration import build_command


@pytest.mark.parametrize('second',[None,16,24])
def test_fallback_sweep_changes_real_q2_depth_not_pipeline_depth(second,tmp_path):
    specs = arms(second)
    (tmp_path/'raven_prompts.json').write_text('[{"eos_token_ids":[65505]}]')
    for spec in specs:
        assert spec['K']==8 and spec['schedule']['pipeline_levels']==4
        assert spec['schedule']['q2_loop']==second
        assert spec['q1_only'] is (second is None)
        command,env,_,_ = build_command(tmp_path,tmp_path/spec['name'],8,
            'raven_pipeline_depth',spec,rounds=1,ids=[2],cap=384)
        assert ('--q1-only' in command) is (second is None)
        assert command[command.index('--second')+1]==str(second or 16)
        assert '--respect-eos' in command
        assert env[FLAG]==spec['env'][FLAG]
        assert env['LOOPSPEC_RAVEN_ORDINARY_CORE_K']=='1'
        if spec['arm']=='fusion':
            assert (spec['nodes'],spec['depth'],spec['gate'])==(8,6,2)
    assert specs[2]['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_SPAN']=='1'
    assert specs[3]['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_SPAN']=='2'
    assert specs[2]['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES']==specs[3]['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES']=='4'


def test_invalid_fallback_depth_rejected_before_launch():
    with pytest.raises(ValueError,match='fallback depth'):
        arms(8)
