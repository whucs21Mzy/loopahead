import importlib
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    return importlib.import_module('benchmark_core_wait')


def test_separate_kernel_and_schedule_factors(module):
    specs = {row['name']: row for row in module.arms()}
    previous = specs['fusion_previous']['env']
    assert specs['fusion_rms']['env'] == {**previous, module.RMS: '1'}
    assert specs['fusion_adapter']['env'] == {**previous, module.ADAPTER: '1'}
    assert specs['fusion_kernels']['env'] == {**previous, module.RMS: '1', module.ADAPTER: '1'}
    assert specs['fusion_park_early']['env'] == {**previous, module.PARK: 'park_deep'}
    assert specs['fusion_park_final']['env'] == {
        **previous, module.PARK: 'park_deep', module.HOLD: 'until_final'}
    assert all(row['mem_fraction_static'] == 0.70 for row in specs.values())
    assert all(not row.get('forced') for row in specs.values())
    assert previous['LOOPSPEC_RAVEN_JOINT_Q1_POST'] == '1'
    assert previous['LOOPSPEC_RAVEN_Q1_BULK_MATERIALIZE'] == '0'


def test_fair_optimized_controls_are_always_present(module):
    from benchmark_q1_tail_sources import select_arms
    selected = select_arms('fusion_kernels', arm_builder=module.arms)
    assert [row['name'] for row in selected] == [
        'loopspec', 'loopspec_k', 'loopspec_rms', 'loopspec_kernels', 'fusion_kernels']
    reference = selected[-2]
    assert reference['env'][module.RMS] == reference['env'][module.ADAPTER] == '1'
    assert reference['arm'] == 'loopspec'
    assert reference['env'][module.PARK] == 'off'


def test_default_screen_not_diagnostics(module, monkeypatch):
    runner = Mock()
    monkeypatch.setattr(module, 'run_matched', runner)
    module.main(['--root', 'example', '--ids', '0,1'])
    args, kwargs = runner.call_args
    assert args[0][:4] == ['--cap', '384', '--ids', '2,3,6']
    assert args[0][-2:] == ['--ids', '0,1']
    assert 'shadow' not in args[0][5] and 'check' not in args[0][5]
    assert kwargs['family'] == 'raven_core_wait'


def test_shadow_counts_and_timing_exclusion(module, monkeypatch):
    spec = next(row for row in module.arms() if row['name'] == 'fusion_conflict_shadow')
    monkeypatch.setattr(module, 'post_summary', lambda *a, **kw: {
        'spec': spec, 'eligible': True, 'timing_eligible': True, 'notes': []})
    result = module.summarize({}, [{'metrics': {'ordinary_conflict_candidate_rows': 4,
        'recurrent_rows': 32, 'ordinary_core_model_batches': 8}}], None, cap=384)
    assert not result['timing_eligible'] and result['eligible']
    assert result['ordinary_conflict']['ordinary_conflict_candidate_rows'] == 4
    assert result['work']['ordinary_core_model_batches'] == 8
    assert result['work']['recurrent_rows'] == 32
