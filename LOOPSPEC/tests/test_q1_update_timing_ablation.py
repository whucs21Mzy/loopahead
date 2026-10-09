"""Three-arm preparation/audit/report invariants without GPU discovery."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import benchmark_block_pipeline_ablation as paired
import benchmark_q1_update_timing_ablation as timing


def fusion():
    return dict(name='fusion_best', arm='fusion', mode='online8', updates='q1',
        nodes=8, depth=6, gate=2, K=1, second=2, context_length=2048,
        env={'LOOPSPEC_Q1_TREE_SUFFIX_BACKOFF':'1', 'LOOPSPEC_OURO_FUSED_SILU':'1'})


def test_only_q1_publication_eligibility_changes_not_readouts_or_block_scheduling():
    source = fusion()
    arms = timing.ablation_arms(source)
    timing.assert_only_timing_diff(arms)
    assert timing.FLAG not in source['env']
    assert [arm['env'][timing.FLAG] for arm in arms] == list(timing.TIMINGS)
    assert all(arm['updates']=='q1' and arm['nodes']==8 and arm['depth']==6 for arm in arms)
    assert all(arm['env'][timing.BLOCK_FLAG]=='1' and arm['env'][timing.HISTORY_FLAG]=='1' for arm in arms)
    assert not any(arm.get('history_only') or arm.get('committed_only') for arm in arms)
    arms[1]['env']['LOOPSPEC_OURO_FUSED_SILU']='0'
    with pytest.raises(ValueError, match='Only q1 logit update timing'):
        timing.assert_only_timing_diff(arms)


@pytest.mark.parametrize('change', [dict(updates='q1,final'), dict(temperature=1),
    dict(q1_only=True), dict(history_only=True), dict(committed_only=True)])
def test_full_target_q1_readouts_only_and_existing_best_defaults_are_required(change):
    spec=fusion()
    spec.update(change)
    with pytest.raises(ValueError, match='full-target greedy'):
        timing.ablation_arms(spec)


@pytest.mark.parametrize('flag,value', [('LOOPSPEC_Q1_TREE_TAIL_SOURCE','history'),
    ('LOOPSPEC_Q1_TREE_COMPUTED_ANCHOR','repair'),
    ('LOOPSPEC_Q1_TREE_OVERLAY_DELAY_CYCLES','4')])
def test_extra_proposal_or_state_policy_is_not_added_to_the_ablation(flag,value):
    spec=fusion()
    spec['env'][flag]=value
    with pytest.raises(ValueError):
        timing.ablation_arms(spec)


def record(mode):
    metrics=dict(ordinary_causal_block_pipeline_enabled=1, ordinary_causal_enabled=1,
        ordinary_causal_wide_arenas=1, ordinary_q1_topk_enabled=1, ordinary_q1_topk_rows=1,
        committed_extra_tokens=0, decode_tokens=1, decode_seconds=.1, pipeline_cycles=2,
        q1_tree_calls=1, q1_tree_coverage_ngram_history_enabled=1,
        q1_tree_coverage_update_timing_enabled=1, q1_tree_memory_online=1,
        q1_tree_topk_online=int(mode!='history_only'),
        q1_tree_branch_logit_overlay=int(mode=='early'),
        ordinary_q2_topk_enabled=0, q1_tree_target_logits=0,
        q1_tree_coverage_update_timing_final_inputs_with_q1_row=1,
        q1_tree_coverage_update_timing_promoted_final_rows=int(mode!='history_only'))
    metrics.update({'q1_tree_coverage_update_mode_'+name:int(mode==name) for name in timing.TIMINGS})
    return dict(round=0, prompt_id=0, output_ids=[1,2], prompt_token_ids=[9], text='example',
        finish_reason={'type':'length'}, metrics=metrics)


@pytest.mark.parametrize('mode', timing.TIMINGS)
def test_requested_mode_is_verified_in_actual_server_metrics(mode):
    assert timing.audit_records([record(mode)], cap=128, timing=mode)['all_early_channels_checked']
    other = next(name for name in timing.TIMINGS if name!=mode)
    with pytest.raises(ValueError, match='does not match'):
        timing.audit_records([record(mode)], cap=128, timing=other)


@pytest.mark.parametrize('mode', ['history_only','committed'])
@pytest.mark.parametrize('key', ['q1_tree_branch_overlay_hits','q1_tree_coverage_computed_hits',
    'q1_tree_coverage_future_hits','q1_tree_coverage_suffix_local_hits'])
def test_no_early_cache_can_leak_into_delayed_or_history_only_controls(mode,key):
    row=record(mode)
    row['metrics'][key]=1
    with pytest.raises(ValueError, match='bypassed'):
        timing.audit_records([row], cap=128, timing=mode)


def test_ignored_update_switch_and_final_layer_substitution_fail_the_audit():
    row=record('early')
    row['metrics']['q1_tree_target_logits']=1
    with pytest.raises(ValueError, match='q1_tree_target_logits'):
        timing.audit_records([row], cap=128, timing='early')
    row=record('history_only')
    row['metrics']['q1_tree_coverage_update_timing_hits']=1
    with pytest.raises(ValueError, match='promoted/consumed'):
        timing.audit_records([row], cap=128, timing='history_only')


@pytest.mark.parametrize('source', ['context_cache', 'branch_overlay'])
def test_history_only_cannot_construct_candidates_from_q1_rows(source):
    row = record('history_only')
    row['metrics']['q1_tree_candidate_nodes_' + source] = 1
    with pytest.raises(ValueError, match='still used q1 memory'):
        timing.audit_records([row], cap=128, timing='history_only')


def test_new_report_keeps_all_three_arms_outputs_gamma_and_separate_contrasts(tmp_path):
    config=dict(S=4,arms=timing.ablation_arms(fusion()))
    results={name:[record(mode)] for name,mode in zip(timing.ARMS,timing.TIMINGS,strict=True)}
    for name,seconds in zip(timing.ARMS,(.3,.2,.1),strict=True):
        results[name][0]['metrics']['decode_seconds']=seconds
    pair=timing.report_group(tmp_path,dict(model='Ouro-1.4B',benchmark='math500',requests=1),
        7,results,config=config,cap=128)
    assert pair['early_vs_committed_speedup']==2
    assert pair['committed_vs_history_speedup']==pytest.approx(1.5)
    assert pair['all_ids_exact']
    assert all(pair['arms'][name]['gamma_cycle']==2 for name in timing.ARMS)
    assert all((tmp_path/f'{name}_outputs.txt').read_text().endswith('example\n\n') for name in timing.ARMS)
    assert json.loads((tmp_path/'comparison.json').read_text())['complete']


def test_legacy_two_arm_csv_is_unchanged_and_three_arm_rows_are_supported():
    arms=('block_pipeline_on','block_pipeline_off')
    assert 'on_tok_s' in paired.table_columns(arms)
    assert 'off_gamma_cycle' in paired.table_columns(arms)
    pair=dict(arms={name:dict(tok_s=10,gamma_cycle=2,cycles=4) for name in timing.ARMS})
    row=paired.table_row(pair,timing.ARMS)
    assert row['early_q1_tok_s']==10 and row['committed_q1_gamma_cycle']==2
    assert 'on_tok_s' not in paired.table_columns(timing.ARMS)


def test_rotation_changes_first_arm_without_changing_any_settings():
    arms=timing.ablation_arms(fusion())
    plan=dict(models=['model'],configs={'model':{'arms':arms}},rotate_arm_order=True)
    orders=[paired.experiment_arm_order(plan,dict(model='model',benchmark=task))
        for task in paired.BENCHMARKS[:3]]
    assert {order[0]['name'] for order in orders}==set(timing.ARMS)
    assert all(sorted(a['name'] for a in order)==sorted(timing.ARMS) for order in orders)


def test_speed_only_arms_disable_only_the_common_timing_ledger():
    diagnostic = timing.ablation_arms(fusion())
    speed = timing.ablation_arms(fusion(), ledger=False)
    timing.assert_only_timing_diff(speed)
    for before, after in zip(diagnostic, speed, strict=True):
        assert after['env'][timing.LEDGER_FLAG] == '0'
        after['env'][timing.LEDGER_FLAG] = '1'
        assert before == after


def test_different_ledger_settings_cannot_be_mixed_in_one_contrast():
    arms = timing.ablation_arms(fusion(), ledger=False)
    arms[1]['env'][timing.LEDGER_FLAG] = '1'
    with pytest.raises(ValueError, match='Only q1 logit update timing'):
        timing.assert_only_timing_diff(arms)


@pytest.mark.parametrize('value', ['0', 0, None])
def test_ledger_option_requires_a_boolean(value):
    with pytest.raises(ValueError, match='explicitly ON or OFF'):
        timing.ablation_arms(fusion(), ledger=value)


def test_speed_only_audit_checks_actual_ledger_and_still_rejects_early_leaks():
    row = record('committed')
    row['metrics']['q1_tree_coverage_update_timing_enabled'] = 0
    assert not timing.audit_records([row], cap=128, ledger=False)['timing_ledger_enabled']
    with pytest.raises(ValueError, match='ledger does not match'):
        timing.audit_records([row], cap=128, ledger=True)
    row['metrics']['q1_tree_coverage_computed_hits'] = 1
    with pytest.raises(ValueError, match='bypassed'):
        timing.audit_records([row], cap=128, ledger=False)


def test_speed_only_report_labels_uncollected_receipts(tmp_path):
    config = dict(S=4, arms=timing.ablation_arms(fusion(), ledger=False))
    results = {name: [record(mode)] for name, mode in zip(timing.ARMS, timing.TIMINGS, strict=True)}
    for rows in results.values():
        rows[0]['metrics']['q1_tree_coverage_update_timing_enabled'] = 0
    pair = timing.report_group(tmp_path, dict(model='Ouro-1.4B', requests=1),
        0, results, config=config, cap=128)
    assert pair['timing_ledger_enabled'] is False
    assert 'receipts and lead are not collected' in pair['note']
    assert pair['early_vs_committed_speedup'] == 1
