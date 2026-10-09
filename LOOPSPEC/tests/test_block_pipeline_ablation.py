"""CPU-only ablation invariants; no CUDA context or GPU discovery."""
from types import SimpleNamespace as NS
from pathlib import Path
import sys

import pytest

from sglang_recurrent.loopspec.ordinary_causal import configure_block_pipeline_runtime

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from benchmark_block_pipeline_ablation import ablation_arms, assert_only_schedule_diff, audit_records


def executor():
    return NS(ordinary_causal_wide=True, ordinary_causal_active=True,
              tree_memory=object(), graph_runner=object(), repair_policy=object())


def configure(e, value, **kw):
    configure_block_pipeline_runtime(e, tree=True, cache_only=True, sampling=False,
                                     value=value, **kw)


def test_off_keeps_allocated_graphs_tree_and_feature_objects():
    e = executor()
    tree, graph, repair = e.tree_memory, e.graph_runner, e.repair_policy
    configure(e, '0')
    assert e.ordinary_causal_wide
    assert not e.ordinary_causal_active
    assert not e.ordinary_causal_block_pipeline_enabled
    assert e.tree_memory is tree and e.graph_runner is graph and e.repair_policy is repair


def test_default_on_does_not_activate_an_inactive_existing_scheduler(monkeypatch):
    monkeypatch.delenv('LOOPSPEC_Q1_TREE_BLOCK_PIPELINE', raising=False)
    e=executor()
    e.ordinary_causal_active=False
    configure_block_pipeline_runtime(e, tree=True, cache_only=True, sampling=False)
    assert e.ordinary_causal_block_pipeline_enabled
    assert not e.ordinary_causal_active


def test_on_keeps_existing_active_state():
    e=executor()
    configure(e, '1')
    assert e.ordinary_causal_active and e.ordinary_causal_block_pipeline_enabled


@pytest.mark.parametrize('value', ['off', 'false', '2', ''])
def test_invalid_switch_is_not_silently_ignored(value):
    with pytest.raises(ValueError, match='must be 0 or 1'):
        configure(executor(), value)


@pytest.mark.parametrize('kw', [dict(tree=False), dict(cache_only=False),
    dict(sampling=True), dict(incompatible=True)])
def test_unsupported_ablation_paths_fail_before_decode(kw):
    args=dict(tree=True, cache_only=True, sampling=False, value='0')
    args.update(kw)
    with pytest.raises(ValueError, match='greedy cache-only'):
        configure_block_pipeline_runtime(executor(), **args)


def test_off_needs_previously_active_arenas():
    e=executor()
    e.ordinary_causal_active=False
    with pytest.raises(ValueError, match='always-active ordinary arenas'):
        configure(e, '0')


def test_off_uses_environment_switch(monkeypatch):
    monkeypatch.setenv('LOOPSPEC_Q1_TREE_BLOCK_PIPELINE','0')
    e=executor()
    configure_block_pipeline_runtime(e,tree=True,cache_only=True,sampling=False)
    assert not e.ordinary_causal_active


def test_experiment_arms_do_not_change_tree_kernels_or_input_settings():
    fusion = dict(name='fusion_best', arm='fusion', mode='online8', updates='q1',
        nodes=8, depth=6, gate=2, env={'LOOPSPEC_OURO_FUSED_SILU':'1'},
        K=1, second=2, context_length=2048)
    arms = ablation_arms(fusion)
    assert_only_schedule_diff(arms)
    assert 'LOOPSPEC_Q1_TREE_BLOCK_PIPELINE' not in fusion['env']
    arms[1]['depth'] = 5
    with pytest.raises(ValueError, match='Only runtime block scheduling'):
        assert_only_schedule_diff(arms)


def test_block_controls_pin_history_and_early_q1_in_both_arms():
    fusion = dict(name='fusion_best', arm='fusion', mode='online8', updates='q1',
        env={'LOOPSPEC_Q1_TREE_NGRAM_HISTORY': '0',
             'LOOPSPEC_Q1_TREE_LOGIT_UPDATE_TIMING': 'committed'})
    arms = ablation_arms(fusion)
    assert all(a['env']['LOOPSPEC_Q1_TREE_NGRAM_HISTORY'] == '1' for a in arms)
    assert all(a['env']['LOOPSPEC_Q1_TREE_LOGIT_UPDATE_TIMING'] == 'early' for a in arms)
    arms[1]['env']['LOOPSPEC_Q1_TREE_LOGIT_UPDATE_TIMING'] = 'committed'
    with pytest.raises(ValueError, match='must remain ON'):
        assert_only_schedule_diff(arms)


def record(enabled):
    return dict(round=0, prompt_id=0, output_ids=[1,2], finish_reason={'type':'length'},
        metrics=dict(ordinary_causal_block_pipeline_enabled=int(enabled),
            ordinary_causal_enabled=int(enabled), ordinary_causal_wide_arenas=1,
            ordinary_q1_topk_enabled=1, ordinary_causal_births=0,
            ordinary_causal_extra_finals=0, committed_extra_tokens=0,
            committed_multi_token_cycles=0, decode_tokens=1, q1_tree_calls=1))


def test_audit_checks_actual_off_metrics_not_only_environment():
    row=record(False)
    assert audit_records([row], enabled=False, cap=128)['switch_verified']
    row['metrics']['committed_extra_tokens']=1
    with pytest.raises(ValueError, match='off arm still has'):
        audit_records([row], enabled=False, cap=128)


def test_audit_catches_silent_switch_and_missing_graph_arena_metrics():
    with pytest.raises(ValueError, match='block_pipeline_enabled'):
        audit_records([record(True)], enabled=False, cap=128)
    row=record(False)
    del row['metrics']['ordinary_causal_wide_arenas']
    with pytest.raises(ValueError, match='wide_arenas'):
        audit_records([row], enabled=False, cap=128)


def test_audit_refuses_duplicate_identity_and_invalid_stop():
    row=record(False)
    with pytest.raises(ValueError, match='Duplicate request'):
        audit_records([row,row], enabled=False, cap=128)
    row['finish_reason']['type']='error'
    with pytest.raises(ValueError, match='unexpected length/stop'):
        audit_records([row], enabled=False, cap=128)
