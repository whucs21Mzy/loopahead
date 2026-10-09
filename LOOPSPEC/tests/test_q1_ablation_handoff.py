"""Portable evidence and whole-group replay, without a CUDA context."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import q1_ablation_handoff as handoff
import benchmark_q1_update_timing_ablation as timing


@pytest.fixture
def package(tmp_path):
    path = tmp_path/'package'
    path.mkdir()
    prompts = path/'inputs.json'
    handoff.write(prompts, [dict(prompt_id=0, input_ids=[1, 5], eos_token_ids=[2],
        text='test', until=['END'])])
    fusion = dict(name='fusion', arm='fusion', mode='online8', updates='q1',
        nodes=8, depth=6, gate=2, K=1, env={}, model_path='/source/models/model')
    document = dict(schema='q1_ablation_handoff_v1', completed_groups=1, pending_groups=1,
        total_groups=2, blocked_execution_hosts=['guava'],
        runtime_sha256={}, source_environment_sha256={},
        files_sha256={'inputs.json':handoff.sha(prompts)}, model_metadata_sha256={'model':{}},
        configs={'model':dict(family='ouro', S=4, arms=timing.ablation_arms(fusion))},
        jobs=[dict(model='model', benchmark='gsm8k-cot', requests=1,
            input_sha256=handoff.sha(prompts), input_file='inputs.json',
            replay_arms=list(handoff.ARMS), source_partial_arms=[dict(arm='history_only', state='complete')])])
    handoff.write(path/'handoff.json', document)
    return path


def test_checked_package_and_dry_run_never_launch_or_create_results(package, tmp_path, monkeypatch):
    monkeypatch.setattr(handoff, 'assert_idle', lambda gpu: pytest.fail('dry run inspected GPU'))
    monkeypatch.setattr(handoff.subprocess, 'run', lambda *a, **k: pytest.fail('dry run launched a command'))
    output = tmp_path/'results'
    result = handoff.run(package, output, gpu=0, models_root=tmp_path/'models', execute=False)
    assert result['groups'] == 1 and result['arm_runs'] == result['requests'] == 3
    assert result['launched'] is False and not output.exists()


def test_source_host_cannot_execute_even_with_explicit_run(package, tmp_path, monkeypatch):
    monkeypatch.setattr(handoff.socket, 'gethostname', lambda:'guava.cluster')
    monkeypatch.setattr(handoff, 'assert_idle', lambda gpu: pytest.fail('source GPU inspected'))
    with pytest.raises(RuntimeError, match='forbidden on the source server'):
        handoff.run(package, tmp_path/'results', gpu=9, models_root=tmp_path, execute=True)
    assert not (tmp_path/'results').exists()


@pytest.mark.parametrize('target', ['input', 'identities', 'arms', 'counts', 'runtime', 'escape'])
def test_tampered_package_fails_closed(package, target):
    document = handoff.read(package/'handoff.json')
    if target == 'input':
        (package/'inputs.json').write_text('[]')
    elif target == 'identities':
        document['jobs'][0]['requests'] = 2
    elif target == 'arms':
        document['jobs'][0]['replay_arms'] = ['early_q1']
    elif target == 'counts':
        document['completed_groups'] = 2
    elif target == 'runtime':
        document['runtime_sha256']['pyproject.toml'] = 'wrong'
    else:
        document['files_sha256']['../outside.json'] = 'wrong'
    handoff.write(package/'handoff.json', document)
    with pytest.raises((ValueError, FileNotFoundError)):
        handoff.check(package)


def test_cost_policy_is_explicit_and_identical_across_all_arms(package, tmp_path):
    document = handoff.read(package/'handoff.json')
    for arm in document['configs']['model']['arms']:
        arm['env'].update({handoff.COST:'net', handoff.PROFILE:'source_gpu_costs'})
    with pytest.raises(ValueError, match='explicit --cost-policy'):
        handoff.relocated_config(document, 'model', tmp_path, ledger=False, cost_policy=None)
    with pytest.raises(ValueError, match='separately calibrated'):
        handoff.relocated_config(document, 'model', tmp_path, ledger=False, cost_policy='target-profile')
    config = handoff.relocated_config(document, 'model', tmp_path, ledger=False, cost_policy='off')
    timing.assert_only_timing_diff(config['arms'])
    assert all(a['env'][handoff.COST] == 'off' and handoff.PROFILE not in a['env']
        and a['env'][handoff.LEDGER] == '0' for a in config['arms'])
    assert all(a['model_path'] == str((tmp_path/'model').resolve()) for a in config['arms'])
    assert document['configs']['model']['arms'][0]['env'][handoff.PROFILE] == 'source_gpu_costs'


@pytest.mark.parametrize('gpu', [0, 6, 17])
def test_other_host_physical_gpu_indices_are_not_guava_hardcoded(package, tmp_path, gpu):
    result = handoff.run(package, tmp_path/'out', gpu=gpu, models_root=tmp_path)
    assert result['gpu'] == gpu and result['launched'] is False


@pytest.mark.parametrize('gpu,rounds', [(-1,1), (True,1), (0,0), (0,True)])
def test_invalid_execution_selection_is_rejected(package, tmp_path, gpu, rounds):
    with pytest.raises(ValueError):
        handoff.run(package, tmp_path/'out', gpu=gpu, rounds=rounds, models_root=tmp_path)


def test_partial_model_never_enters_five_task_means():
    rows = [dict(model='complete', benchmark=str(i), content_speedup=1+i/10,
        timing_speedup=.99, content_cycles_per_token_ratio=.9, timing_cycles_per_token_ratio=1)
        for i in range(5)]
    rows += [dict(rows[0], model='partial')]
    result = handoff.model_means(rows, [str(i) for i in range(5)])
    assert [r['model'] for r in result] == ['complete']
    assert result[0]['content_speedup'] == pytest.approx(1.2)


def test_target_replay_recomputes_all_three_arms_and_rotates_repeats(package, tmp_path, monkeypatch):
    import benchmark_chat_exploration as shared
    import benchmark_q1_continuous_coverage as coverage
    monkeypatch.setattr(handoff.socket, 'gethostname', lambda:'target')
    monkeypatch.setattr(handoff, 'REPO', tmp_path)
    monkeypatch.setattr(handoff, 'assert_idle', lambda gpu: None)
    monkeypatch.setattr(shared, 'source_digest', lambda:'serving')
    monkeypatch.setattr(coverage, 'strict_source_digest', lambda:'strict')
    monkeypatch.setattr(coverage, 'assert_frozen', lambda digest:None)
    calls = []
    def run_one(path, gpu, family, spec, phase, rounds, ids, cap):
        calls.append((spec['name'], gpu, rounds, cap))
        assert handoff.read(path/'ouro_prompts.json')[0]['until'] == ['END']
        return dict(state='complete', records_complete=True), [spec['name']]
    monkeypatch.setattr(shared, 'run_one', run_one)
    monkeypatch.setattr(timing, 'audit_records', lambda *a, **k:None)
    monkeypatch.setattr(timing, 'report_group', lambda path, job, gpu, results, **kw:
        dict(job, gpu=gpu, complete=True, actual_arms=sorted(results)))
    output = tmp_path/'target_results'
    result = handoff.run(package, output, gpu=0, models_root=tmp_path, rounds=2, execute=True)
    assert result['completed_groups'] == 2
    assert len(calls) == 6 and {c[0] for c in calls} == set(handoff.ARMS)
    assert all(c[1:] == (0,1,1024) for c in calls)
    assert calls[0][0] != calls[3][0]
    assert handoff.read(output/'status.json')['state'] == 'complete'
    assert all(not p['source_timings_reused'] for p in handoff.read(output/'summary.json'))
    with pytest.raises(FileExistsError, match='new target result directory'):
        handoff.run(package, output, gpu=0, models_root=tmp_path, execute=True)


@pytest.mark.parametrize('memory,processes', [('900, 0\n',''), ('0, 0\n','1234\n'), ('0, 101\n','')])
def test_busy_or_invalid_target_gpu_is_never_authorized(monkeypatch, memory, processes):
    outputs = iter([memory, processes])
    monkeypatch.setattr(handoff.subprocess, 'run', lambda *a, **k:SimpleNamespace(stdout=next(outputs)))
    with pytest.raises(RuntimeError, match='not verifiably idle'):
        handoff.assert_idle(0)


def test_published_handoff_counts_and_source_inputs():
    package = Path(__file__).resolve().parents[1]/'docs/data/q1_handoff_20261009'
    document = handoff.check(package)
    assert (document['completed_groups'], document['pending_groups']) == (34,6)
    assert document['pending_requests_all_arms'] == 2412
    assert sum(j['requests'] for j in document['jobs']) == 804
    assert len(document['files_sha256']) == 9
    assert all(j['replay_arms'] == list(handoff.ARMS) for j in document['jobs'])
    assert document['source_server_submit_new_jobs'] is False
