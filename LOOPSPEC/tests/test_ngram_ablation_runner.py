"""No device discovery: check factor isolation, metrics, and queue dependency."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import benchmark_ngram_ablation as ngram


def fusion():
    return dict(name='fusion_best', arm='fusion', mode='online8', updates='q1',
        nodes=8, depth=6, gate=2, K=1, second=2, context_length=2048,
        env={'LOOPSPEC_Q1_TREE_SUFFIX_BACKOFF': '1', 'LOOPSPEC_OURO_FUSED_SILU': '1'})


def test_only_raw_history_switch_differs_and_block_remains_on():
    source = fusion()
    arms = ngram.ablation_arms(source)
    ngram.assert_only_history_diff(arms)
    assert ngram.FLAG not in source['env'] and ngram.BLOCK_FLAG not in source['env']
    assert arms[0]['nodes'] == arms[1]['nodes'] == 8
    assert all(arm['env'][ngram.BLOCK_FLAG] == '1' for arm in arms)
    assert all(arm['env']['LOOPSPEC_Q1_TREE_SUFFIX_BACKOFF'] == '1' for arm in arms)
    arms[1]['depth'] = 5
    with pytest.raises(ValueError, match='Only historical n-gram'):
        ngram.assert_only_history_diff(arms)


def test_block_off_is_not_a_valid_ngram_control():
    arms = ngram.ablation_arms(fusion())
    arms[1]['env'][ngram.BLOCK_FLAG] = '0'
    with pytest.raises(ValueError, match='Block pipeline must remain ON'):
        ngram.assert_only_history_diff(arms)


def test_ngram_controls_explicitly_restore_early_q1_updates():
    spec = fusion()
    spec['env'][ngram.TIMING_FLAG] = 'committed'
    arms = ngram.ablation_arms(spec)
    assert all(a['env'][ngram.TIMING_FLAG] == 'early' for a in arms)
    arms[0]['env'][ngram.TIMING_FLAG] = 'history_only'
    with pytest.raises(ValueError, match='Early q1 updates must remain ON'):
        ngram.assert_only_history_diff(arms)


@pytest.mark.parametrize('change', [dict(q1_only=True), dict(history_only=True),
    dict(committed_only=True), dict(temperature=1), dict(updates='history')])
def test_ngram_ablation_keeps_full_target_and_early_local_updates(change):
    spec = fusion()
    spec.update(change)
    with pytest.raises(ValueError, match='full-target greedy'):
        ngram.ablation_arms(spec)


def test_secondary_historical_tail_index_is_not_silently_retained():
    spec = fusion()
    spec['env']['LOOPSPEC_Q1_TREE_TAIL_SOURCE'] = 'history'
    with pytest.raises(ValueError, match='separate historical tail index'):
        ngram.ablation_arms(spec)


def record(enabled):
    metrics = dict(ordinary_causal_block_pipeline_enabled=1, ordinary_causal_enabled=1,
        ordinary_causal_wide_arenas=1, ordinary_q1_topk_enabled=1,
        ordinary_q1_topk_rows=1, committed_extra_tokens=0, decode_tokens=1,
        q1_tree_calls=0, q1_tree_coverage_ngram_history_enabled=int(enabled))
    metrics.update({ngram.PREFIX + key: 0 for key in ngram.HISTORY_COUNTERS})
    if enabled:
        metrics[ngram.PREFIX + 'history_seed_patterns'] = 3
    return dict(round=0, prompt_id=0, output_ids=[1, 2],
        finish_reason={'type': 'length'}, metrics=metrics)


@pytest.mark.parametrize('enabled', [True, False])
def test_actual_metrics_verify_both_memory_switch_and_preserved_block_pipeline(enabled):
    row = record(enabled)
    assert ngram.audit_records([row], enabled=enabled, cap=128)['block_pipeline_always_on']
    row['metrics']['ordinary_causal_enabled'] = 0
    with pytest.raises(ValueError, match='ordinary_causal_enabled'):
        ngram.audit_records([row], enabled=enabled, cap=128)


@pytest.mark.parametrize('key', ngram.HISTORY_COUNTERS)
def test_off_rejects_each_kind_of_historical_work(key):
    row = record(False)
    row['metrics'][ngram.PREFIX + key] = 1
    with pytest.raises(ValueError, match='OFF still performed'):
        ngram.audit_records([row], enabled=False, cap=128)


def test_switch_missing_or_silently_ignored_fails_audit():
    with pytest.raises(ValueError, match='switch was ignored'):
        ngram.audit_records([record(True)], enabled=False, cap=128)
    row = record(False)
    del row['metrics'][ngram.PREFIX + 'history_retrieval_calls']
    with pytest.raises(ValueError, match='Missing/invalid'):
        ngram.audit_records([row], enabled=False, cap=128)


def test_dependency_requires_all_pairs_and_does_not_release_on_failure(tmp_path):
    path = tmp_path / 'status.json'
    path.write_text(json.dumps(dict(state='running', finished_pairs=9, total_pairs=40)))
    assert not ngram.dependency_progress(tmp_path)[0]
    path.write_text(json.dumps(dict(state='complete', finished_pairs=9, total_pairs=40)))
    with pytest.raises(RuntimeError, match='incomplete pair accounting'):
        ngram.dependency_progress(tmp_path)
    path.write_text(json.dumps(dict(state='completed_with_failures', finished_pairs=40, total_pairs=40)))
    assert ngram.dependency_progress(tmp_path)[0]
    path.write_text(json.dumps(dict(state='failed', finished_pairs=40, total_pairs=40)))
    with pytest.raises(RuntimeError, match='Dependency failed'):
        ngram.dependency_progress(tmp_path)


def test_on_requires_prompt_history_seeding_but_off_may_have_no_tree_calls():
    row = record(True)
    row['metrics'][ngram.PREFIX + 'history_seed_patterns'] = 0
    with pytest.raises(ValueError, match='did not seed'):
        ngram.audit_records([row], enabled=True, cap=128)
    audit = ngram.audit_records([record(False)], enabled=False, cap=128)
    assert audit['q1_tree_calls'] == 0 and audit['ordinary_q1_topk_rows'] == 1


def test_queued_work_does_not_query_or_touch_devices_until_dependency_finishes(tmp_path, monkeypatch):
    import benchmark_q1_continuous_coverage as frozen
    monkeypatch.setattr(frozen, 'assert_frozen', lambda expected: None)
    current = tmp_path / 'current'
    prior = tmp_path / 'prior'
    current.mkdir()
    prior.mkdir()
    (current / 'status.json').write_text(json.dumps(dict(state='prepared')))
    status_path = prior / 'status.json'
    status_path.write_text(json.dumps(dict(state='running', finished_pairs=9, total_pairs=40)))
    queries, sleeps = [], []

    def query(*, allowed_gpus):
        assert ngram.dependency_progress(prior)[0]
        queries.append(allowed_gpus)
        return set(ngram.GPUS), {'query_ok': True}

    def sleep(seconds):
        sleeps.append(seconds)
        status_path.write_text(json.dumps(dict(state='complete', finished_pairs=40, total_pairs=40)))

    ngram.wait_before_run(current, dict(after_experiment=str(prior), strict_source_digest='fixed'),
        query=query, sleep=sleep)
    assert queries == [ngram.GPUS, ngram.GPUS]
    assert sleeps == [20, 20]
    assert json.loads((current / 'status.json').read_text())['idle_streak'] == 2


def test_new_history_counters_survive_server_metrics_serialization():
    from collections import defaultdict
    from types import SimpleNamespace as NS
    from sglang_recurrent.server.metrics import log_decode_metrics
    logs = []
    stats = defaultdict(int, pipeline_cycles=4,
        q1_tree_coverage_ngram_history_enabled=0,
        q1_tree_coverage_history_seed_patterns=0,
        q1_tree_coverage_history_commit_patterns=0,
        q1_tree_coverage_history_retrieval_calls=0,
        q1_tree_coverage_history_disabled_root_fallbacks=2)
    log_decode_metrics(NS(info=lambda fmt, *args: logs.append(fmt % args)), 3, .1, stats)
    result = json.loads(logs[0].split('generation_metrics ', 1)[1])
    assert result[ngram.PREFIX + 'ngram_history_enabled'] == 0
    assert result[ngram.PREFIX + 'history_commit_patterns'] == 0
    assert result[ngram.PREFIX + 'history_disabled_root_fallbacks'] == 2
