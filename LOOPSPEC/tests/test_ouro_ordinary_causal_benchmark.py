"""Command/metric checks without GPU or subprocess execution."""
import importlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
bench=importlib.import_module('benchmark_ouro_ordinary_causal')
stable=importlib.import_module('benchmark_ouro_ordinary_causal_stable')
chat=importlib.import_module('benchmark_chat_exploration')


@pytest.mark.parametrize('stable_control',[False,True])
def test_ouro_commands_choose_model_by_family_not_gpu_and_keep_numerics_matched(tmp_path,stable_control):
    (tmp_path/'ouro_prompts.json').write_text(json.dumps([{'eos_token_ids':[0,2]}]))
    choices=stable.arms() if stable_control else bench.arms()
    for arm in choices:
        command,env,mode,_=chat.build_command(tmp_path,tmp_path/'out',8,'ouro',arm,
            rounds=2,ids=[2,3],cap=512)
        assert command[command.index('--model')+1] == 'models/Ouro-1.4B'
        assert command[command.index('--first')+1] == '1'
        assert '--respect-eos' in command and '--save-output-ids' in command
        assert command[command.index('--triton-kv-splits')+1] == '1'
        if stable_control:
            assert '--tree-decode-attention' in command
            assert env['LOOPSPEC_STABLE_PROJECTION']=='1'
            assert env['LOOPSPEC_Q1_BLOCK_CAUSAL_GRAPH']=='0'
        if 'arena64' in arm['name']:
            assert mode=='online16'  # never --echo-q1-block-consume
            assert env['LOOPSPEC_OURO_ORDINARY_CAUSAL_WIDE']=='1'
            assert env.get('LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE','0')=='0'
    narrow=next(a for a in choices if a['name']=='tree_serial_arena64')
    wide=next(a for a in choices if a['name']=='tree_causal_arena64')
    differing={key for key in wide['env'] if wide['env'][key]!=narrow['env'][key]}
    assert differing=={'LOOPSPEC_OURO_ORDINARY_CAUSAL_START'}


def test_joint_benchmark_isolates_batch_merge_and_exercises_default(tmp_path):
    joint=importlib.import_module('benchmark_ouro_joint_core')
    choices={x['name']:x for x in joint.arms()}
    split,joined=choices['joint_split'],choices['joint_joined']
    assert {k for k in split['env'] if split['env'][k]!=joined['env'][k]}=={'LOOPSPEC_OURO_JOINT_Q1_CORE'}
    for arm in choices.values():
        assert arm['K']==1
        assert 'LOOPSPEC_OURO_ORDINARY_CAUSAL_WIDE' not in arm['env']
        if arm['name'] in ('decode_tree8','joint_joined8'):
            assert arm['mode']=='online8' and arm['nodes']==8 and arm['depth']==6
    assert choices['joint_check']['env']['LOOPSPEC_OURO_JOINT_Q1_CHECK']=='1'


def test_joint_io_benchmark_changes_only_inline_flags():
    io=importlib.import_module('benchmark_ouro_joint_io')
    choices={x['name']:x for x in io.arms()}
    base=choices['joint_joined']
    allowed={'LOOPSPEC_OURO_JOINT_Q1_INLINE_PRE','LOOPSPEC_OURO_JOINT_Q1_INLINE_POST',
             'LOOPSPEC_OURO_JOINT_Q1_CHECK','LOOPSPEC_OURO_JOINT_Q1_PACK_METADATA'}
    for name,spec in choices.items():
        if name=='loopspec': continue
        assert {k:v for k,v in spec.items() if k not in ('name','env')}=={
            k:v for k,v in base.items() if k not in ('name','env')}
        differing={k for k in spec['env'] if spec['env'][k]!=base['env'].get(k)}
        if name=='joint_compact_graphs':
            assert differing=={'LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS'}
            assert spec['env']['LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS']=='4,8,12,16'
            assert spec['nodes']==16 and spec['depth']==6
        else:
            assert differing<=allowed
