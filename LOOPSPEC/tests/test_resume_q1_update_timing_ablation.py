"""Whole-group resume safety; no GPU discovery or model execution."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import resume_q1_update_timing_ablation as resume


@pytest.fixture
def stopped(tmp_path):
    config = dict(family='ouro', arms=[dict(name=name, env={'timing': name}) for name in resume.ARMS])
    plan = dict(jobs=[], configs={'model': config}, source_digest='serving',
        strict_source_digest='strict', models=['model'], runtime=str(tmp_path),
        rounds=1, generation_cap=1024)
    completed = dict(model='model', benchmark='done', complete=True, gpu=8)
    for benchmark, state in [('done', 'complete'), ('later', None), ('partial', 'interrupted_by_user')]:
        path = tmp_path / 'model' / benchmark
        path.mkdir(parents=True)
        resume.write(path / 'ouro_prompts.json', [dict(prompt_id=0)])
        job = dict(model='model', benchmark=benchmark, requests=1,
            input_sha256=resume.digest(path / 'ouro_prompts.json'))
        plan['jobs'].append(job)
        resume.write(path / 'manifest.json', dict(config=config, input_sha256=job['input_sha256'],
            source_digest='serving', strict_source_digest='strict'))
        if state:
            resume.write(path / 'state.json', dict(job, state=state))
        if state == 'complete':
            resume.write(path / 'comparison.json', completed)
    resume.write(tmp_path / 'summary.json', [completed])
    return tmp_path, plan, completed


def test_completed_groups_are_kept_and_interrupted_groups_go_first(stopped):
    root, plan, completed = stopped
    before = {str(p): p.read_bytes() for p in root.rglob('*') if p.is_file()}
    finished, pending, interrupted, preserved = resume.collect_jobs(root, plan)
    assert finished == [completed]
    assert [job['benchmark'] for job in pending] == ['partial', 'later']
    assert [job['benchmark'] for job in interrupted] == ['partial']
    assert list(preserved) == ['model/done/comparison.json']
    assert before == {str(p): p.read_bytes() for p in root.rglob('*') if p.is_file()}


@pytest.mark.parametrize('target', ['input', 'config', 'comparison', 'state', 'summary', 'phase'])
def test_mixed_or_existing_results_are_rejected(stopped, target):
    root, plan, completed = stopped
    if target == 'input':
        resume.write(root / 'model/partial/ouro_prompts.json', [dict(prompt_id=9)])
    elif target == 'config':
        manifest = resume.read(root / 'model/partial/manifest.json')
        manifest['config']['arms'][0]['env']['extra'] = '1'
        resume.write(root / 'model/partial/manifest.json', manifest)
    elif target == 'comparison':
        resume.write(root / 'model/done/comparison.json', dict(completed, gpu=9))
    elif target == 'state':
        resume.write(root / 'model/partial/state.json', dict(state='running'))
    elif target == 'summary':
        resume.write(root / 'summary.json', [completed, completed])
    else:
        (root / 'model/partial/gpu5_ouro' / resume.PHASE).mkdir(parents=True)
    with pytest.raises(ValueError):
        resume.collect_jobs(root, plan)


@pytest.mark.parametrize('gpu', [5, 9])
def test_worker_replays_all_arms_on_assigned_gpu_and_keeps_old_partial_files(stopped, monkeypatch, gpu):
    root, plan, completed = stopped
    phase = resume.PHASE if gpu == 5 else 'benchmark_resume_gpu9_test'
    (root / 'results').mkdir()
    receipt = root / 'resume'
    receipt.mkdir()
    resume.write(root / 'plan.json', plan)
    resume.write(root / 'preflight_summary.json', [dict(model='model', complete=True)])
    old = root / 'model/partial/gpu7_ouro/benchmark/history_only/requests.json'
    old.parent.mkdir(parents=True)
    old.write_text('["old partial output"]')
    _, pending, interrupted, preserved = resume.collect_jobs(root, plan, gpu=gpu, phase=phase)
    recovery = dict(gpus=[gpu], phase=phase, root=str(root), strict_source_digest='strict',
        original_plan_sha256=resume.digest(root / 'plan.json'),
        original_summary_sha256=resume.digest(root / 'summary.json'),
        preflight_summary_sha256=resume.digest(root / 'preflight_summary.json'),
        resume_script_sha256=resume.digest(Path(resume.__file__)), previous_dispatcher_pid=123,
        completed=[completed], pending=pending, interrupted=interrupted,
        preserved_comparison_sha256=preserved, created_at='test')
    resume.write(receipt / 'plan.json', recovery)
    calls, idle_checks, audits = [], [], []
    def run_one(path, gpu, family, spec, phase, rounds, ids, cap):
        calls.append((path.name, gpu, spec['name'], phase, rounds, ids, cap))
        return dict(state='complete', records_complete=True), [spec['name']]
    def report(path, job, gpu, results, **kwargs):
        assert set(results) == set(resume.ARMS)
        return dict(job, gpu=gpu, complete=True)
    shared = SimpleNamespace(build_command=lambda: None, run_one=run_one)
    timing = SimpleNamespace(FLAG='timing', audit_records=lambda records, **kw: audits.append(kw),
        report_group=report, shared=SimpleNamespace(
            experiment_arm_order=lambda p, j: list(reversed(p['configs']['model']['arms'])),
            table_columns=lambda arms: ['model', 'benchmark', 'gpu', 'complete'],
            table_row=lambda p, arms: {k: p[k] for k in ('model', 'benchmark', 'gpu', 'complete')}))
    monkeypatch.setattr(resume, 'frozen_modules', lambda p: (
        shared, timing, SimpleNamespace(assert_frozen=lambda expected: None)))
    monkeypatch.setattr(resume, 'require_dead', lambda pid, **kw: None)
    import run_q1_coverage_when_idle
    monkeypatch.setattr(run_q1_coverage_when_idle, 'assert_gpu_idle',
        lambda gpu, **kw: idle_checks.append((gpu, kw)))
    resume.run(root, receipt, gpu=gpu, phase=phase)
    assert len(calls) == len(audits) == len(idle_checks) == 6
    assert [call[0] for call in calls] == ['partial'] * 3 + ['later'] * 3
    assert all(call[1] == gpu and call[3:] == (phase, 1, None, 1024) for call in calls)
    assert all(check == (gpu, {'allowed_gpus': (gpu,)}) for check in idle_checks)
    assert [call[2] for call in calls[:3]] == list(reversed(resume.ARMS))
    assert old.read_text() == '["old partial output"]'
    assert resume.read(root / 'model/done/comparison.json') == completed
    assert resume.read(root / 'summary.json')[0] == completed
    status = resume.read(root / 'status.json')
    assert status['state'] == 'complete' and status['finished_pairs'] == 3
    assert status['pending_pairs'] == 0 and status['assigned_gpus'] == [gpu]


@pytest.mark.parametrize('coordinator_alive', [False, True])
def test_orphaned_running_group_requires_coordinator_identity_check(stopped, monkeypatch, coordinator_alive):
    root, plan, _ = stopped
    job = next(job for job in plan['jobs'] if job['benchmark'] == 'partial')
    command = ['python', 'resume.py', '--root', str(root), '--worker']
    resume.write(root / 'launcher.json', dict(pid=123, command=command))
    resume.write(root / 'status.json', dict(state='running', pid=123, active_job=job))
    resume.write(root / 'model/partial/state.json', dict(job, state='running'))
    checks = []
    def require_dead(pid, *, expected_command):
        checks.append((pid, expected_command))
        if coordinator_alive:
            raise RuntimeError('Previous coordinator still exists')
    monkeypatch.setattr(resume, 'require_dead', require_dead)
    if coordinator_alive:
        with pytest.raises(RuntimeError, match='still exists'):
            resume.collect_jobs(root, plan, gpu=9, phase='gpu9_test')
    else:
        _, pending, interrupted, _ = resume.collect_jobs(root, plan, gpu=9, phase='gpu9_test')
        assert [job['benchmark'] for job in pending] == ['partial', 'later']
        assert interrupted == [job]
        assert resume.read(root / 'model/partial/state.json')['state'] == 'running'
    assert checks == [(123, command)]


@pytest.mark.parametrize('actual', [[], ['python', 'unrelated.py'], ['python', 'resume.py']])
def test_pid_reuse_is_not_confused_with_live_coordinator(monkeypatch, actual):
    monkeypatch.setattr(Path, 'read_text', lambda path: '123 (process) S 2')
    monkeypatch.setattr(Path, 'read_bytes', lambda path: b'\0'.join(arg.encode() for arg in actual))
    expected = ['python', 'resume.py']
    if actual == expected:
        with pytest.raises(RuntimeError, match='still exists'):
            resume.require_dead(123, expected_command=expected)
    else:
        resume.require_dead(123, expected_command=expected)


@pytest.mark.parametrize('gpu,phase', [(6, 'test'), (True, 'test'), (5.0, 'test'), (9, '../old'), (9, '.')])
def test_invalid_resume_assignment_is_rejected(gpu, phase):
    with pytest.raises(ValueError):
        resume.validate_assignment(gpu, phase)
