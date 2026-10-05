"""Configuration parity: no hidden tree budget, EOS or split changes."""
import importlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]/'scripts'))
bench = importlib.import_module('benchmark_causal_group_attention')
chat = importlib.import_module('benchmark_chat_exploration')


@pytest.mark.parametrize('splits', [1, 8])
def test_grouped_model_control_changes_only_group_flag(tmp_path, splits):
    (tmp_path/'ouro_prompts.json').write_text(json.dumps([{'eos_token_ids': [0, 2]}]))
    choices = {spec['name']: spec for spec in bench.arms(splits=splits)}
    normal, grouped = choices['fusion_native'], choices['fusion_grouped']
    assert {k:v for k,v in normal.items() if k not in ('name', 'env')} == {
            k:v for k,v in grouped.items() if k not in ('name', 'env')}
    assert {k for k in normal['env'] if normal['env'][k] != grouped['env'][k]} == {
        'LOOPSPEC_CAUSAL_GROUP_ATTENTION'}
    for spec in choices.values():
        spec = {**spec, 'prefill_buffer_tokens': 4096}
        cmd, env, _, _ = chat.build_command(tmp_path, tmp_path/'out', 5, 'ouro', spec,
            rounds=2, ids=[0], cap=192)
        assert '--respect-eos' in cmd and '--save-output-ids' in cmd
        assert cmd[cmd.index('--triton-kv-splits')+1] == str(splits)
        assert cmd[cmd.index('--prefill-buffer-tokens')+1] == '4096'
        if spec['arm'] == 'fusion':
            assert spec['nodes'] == 8 and spec['depth'] == 6 and spec['K'] == 1
            assert spec['gate'] == 2
            assert '--tree-decode-attention' in cmd
            assert env['LOOPSPEC_OURO_JOINT_Q1_CORE'] == 'joined'


def test_tensorcore_pair_shares_kernel_and_separately_controls_token_grouping():
    specs = {spec['name']: spec for spec in bench.arms()}
    single, grouped = specs['fusion_tensorcore_single'], specs['fusion_grouped_tensorcore']
    assert single['comparison_reference'] == grouped['comparison_reference'] == single['name']
    assert single['env']['LOOPSPEC_CAUSAL_GROUP_ATTENTION'] == 'tensorcore_single'
    assert grouped['env']['LOOPSPEC_CAUSAL_GROUP_NATIVE_SINGLETONS'] == '0'
    assert single['triton_kv_splits'] == grouped['triton_kv_splits'] == 1


def test_joint_attention_pair_changes_no_model_or_commit_budget():
    specs = {spec['name']: spec for spec in bench.arms()}
    single = specs['fusion_joint_tensorcore_single']
    grouped = specs['fusion_joint_grouped_tensorcore']
    assert {k:v for k,v in single.items() if k not in ('name','env')} == {
        k:v for k,v in grouped.items() if k not in ('name','env')}
    assert single['env']['LOOPSPEC_CAUSAL_GROUP_JOINT'] == grouped['env']['LOOPSPEC_CAUSAL_GROUP_JOINT'] == '1'
