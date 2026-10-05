"""CPU checks: real model identity, Thinking inputs, budgets and strict reporting."""
import importlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
bench = importlib.import_module('benchmark_ouro_family')


@pytest.mark.parametrize('name', bench.MODELS)
def test_model_owned_inputs_and_thinking_prefix(name):
    model = bench.REPO / 'models' / name
    if not model.exists():
        pytest.skip('local checkpoint absent')
    prompts = bench.make_manifest(model, cases=bench.CASES[:1])
    row = prompts[0]
    cfg = bench.model_config(model)
    assert row['model_eos_ids'] == [cfg['eos_token_id']]
    assert cfg['eos_token_id'] in row['eos_token_ids']
    thinking = name.endswith('-Thinking')
    assert row['enable_thinking'] == thinking
    assert ('<think>' in row['text']) == thinking
    assert row['official_literal_backslash_n_count'] == row['text'].count('\\n')
    assert row['official_actual_newline_count'] == row['text'].count('\n')
    assert '<|im_start|>assistant' in row['text']
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model.resolve()), local_files_only=True, trust_remote_code=True)
    assert row['text'] == tok.apply_chat_template(row['messages'], tokenize=False,
        add_generation_prompt=True, enable_thinking=thinking)
    assert row['input_ids'] == tok.encode(row['text'], add_special_tokens=False)


@pytest.mark.parametrize('name', bench.MODELS)
def test_every_arm_keeps_model_target_and_generic_kernel_controls(name, tmp_path):
    model = bench.REPO / 'models' / name
    if not model.exists():
        pytest.skip('local checkpoint absent')
    choices = bench.specs(model)
    assert [s['name'] for s in choices[:3]] == ['sglang_original', 'loopspec_original', 'loopspec_kernels']
    (tmp_path / 'ouro_prompts.json').write_text(json.dumps([dict(eos_token_ids=[0, 2])]))
    kernel = choices[2]
    for s in choices:
        assert (s['K'], s['second'], s['depth'], s['gate']) == (1, 2, 6, 2)
        assert s['context_length'] == 4096 and s['triton_kv_splits'] == 1
        cmd, env, mode, _ = bench.build_command(tmp_path, tmp_path / s['name'], 2, 'ouro', s,
            rounds=2, ids=[0], cap=1024)
        assert cmd[cmd.index('--model') + 1] == str(model.resolve())
        assert '--model-total-ut-steps' not in cmd
        assert '--respect-eos' in cmd and '--save-output-ids' in cmd
        assert cmd[cmd.index('--first') + 1] == '1' and cmd[cmd.index('--second') + 1] == '2'
        if s['arm'] != 'fusion':
            continue
        assert s['nodes'] in (8, 16) and mode == 'online' + str(s['nodes'])
        assert cmd[cmd.index('--tree-nodes') + 1] == str(s['nodes'])
        assert '--tree-decode-attention' in cmd
        assert s['env']['LOOPSPEC_Q1_BLOCK_CAUSAL_GRAPH'] == '0'
        assert s['env']['LOOPSPEC_Q1_TREE_BONUS_PROBE'] == '0'
        for flag in ('LOOPSPEC_OURO_FUSED_ROPE', 'LOOPSPEC_OURO_FUSED_ROPE_KV', 'LOOPSPEC_OURO_FUSED_SILU'):
            assert env[flag] == kernel['env'][flag] == '1'


def test_reference_configuration_is_16_but_family_also_tests_8():
    choices = bench.specs(bench.REPO / 'models/Ouro-1.4B')
    trees = {s['name']: s for s in choices if s['arm'] == 'fusion'}
    assert set(trees) == {'fusion8_d6_b2', 'fusion16_d6_b2', 'fusion8_d6_cover', 'fusion16_d6_cover'}
    for policy in ('b2', 'cover'):
        small, large = trees[f'fusion8_d6_{policy}'], trees[f'fusion16_d6_{policy}']
        assert {k:v for k,v in small.items() if k not in ('name', 'nodes', 'mode', 'env')} == {
            k:v for k,v in large.items() if k not in ('name', 'nodes', 'mode', 'env')}
        assert {k for k in small['env'] if small['env'][k] != large['env'][k]} == {'LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS'}


def row(round_id, prompt_id, ids, seconds=.1):
    return dict(round=round_id, prompt_id=prompt_id, output_ids=ids, prompt_token_ids=[3, 7], text='Final answer: 391',
        finish_reason=dict(type='stop'), metrics=dict(decode_tokens=len(ids)-1, decode_seconds=seconds,
        pipeline_cycles=4, recurrent_rows=12, ordinary_core_model_batches=4,
        q1_tree_target_rows=2, q1_total_forward_passes=1, joint_core_model_batches_saved=1))


def test_primary_subset_is_baseline_defined_and_id_matching_uses_round_identity():
    prompts = [dict(name='math', suite='arithmetic', expected=[391], eos_token_ids=[2])]
    reference = [row(0,0,[8,9,2]), row(1,0,[8,9,2])]
    actual = [row(0,0,[8,9,2]), row(1,0,[8,10,2])]
    spec = dict(name='fusion', arm='fusion')
    r = bench.summarize(spec, actual, reference, prompts)
    assert r['primary']['requests'] == 2
    assert not r['parity_exact'] and r['quality_screen_eligible']
    assert r['strict_exact_requests'] == 1 and r['strict_matched']['requests'] == 1
    assert r['strict_matched']['decode_tokens'] == r['strict_reference']['decode_tokens'] == 2
    assert r['request_checks'][1]['first_difference'] == 1


def test_periodic_baseline_excludes_same_prompt_in_all_arms():
    prompts = [dict(name='bad', suite='mixed', expected=None, eos_token_ids=[2]),
               dict(name='good', suite='arithmetic', expected=[391], eos_token_ids=[2])]
    reference = [row(0,0,[5]*80+[2]), row(0,1,[8,9,2])]
    # A candidate cannot choose to include the baseline's excluded prompt.
    actual = [row(0,0,[8,9,2]), row(0,1,[8,9,2])]
    r = bench.summarize(dict(name='fusion',arm='fusion'),actual,reference,prompts)
    assert r['screened_prompt_ids'] == [1] and r['excluded_prompt_ids'] == [0]
    assert r['primary']['requests'] == 1 and r['primary']['decode_tokens'] == 2


def test_a_candidate_repetition_failure_does_not_improve_its_primary_subset():
    prompts = [dict(name='math', suite='arithmetic', expected=[391], eos_token_ids=[2])]
    ref = [row(0,0,[8,9,2])]
    r = bench.summarize(dict(name='fusion',arm='fusion'),[row(0,0,[5]*80+[2])],ref,prompts)
    assert r['screened_prompt_ids'] == [0]
    assert not r['quality_screen_eligible']
    assert r['primary']['decode_tokens'] == 80 and r['strict_exact_requests'] == 0


def test_core_accounting_and_ar_cycles():
    rows = [row(0,0,[8,9,2])]
    counts = bench.totals(rows)
    assert counts['requests'] == 1
    assert counts['actual_core_batches'] == 4+1-1
    assert counts['valid_core_row_iterations'] == 12+2
    ar = bench.totals(rows,autoregressive=True)
    assert ar['cycles'] == 2 and ar['actual_core_batches'] == ar['valid_core_row_iterations'] == 8
