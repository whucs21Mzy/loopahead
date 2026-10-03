import importlib
from pathlib import Path


def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    return importlib.import_module('benchmark_sibling_reuse')


def test_same_kernel_config_and_fresh_fair_controls(monkeypatch):
    m = module(monkeypatch)
    specs = {a['name']: a for a in m.arms()}
    old, new = specs['fusion_previous'], specs['fusion_sibling']
    assert new == {**old, 'name': 'fusion_sibling', 'env': {
        **old['env'], 'LOOPSPEC_RAVEN_Q1_SIBLING_REUSE': '1'}}
    assert old['env']['LOOPSPEC_RAVEN_FUSED_RMS'] == '1'
    assert specs['loopspec_rms']['env']['LOOPSPEC_RAVEN_FUSED_RMS'] == '1'
    from benchmark_q1_tail_sources import select_arms
    assert [s['name'] for s in select_arms('fusion_sibling', arm_builder=m.arms)] == [
        'loopspec', 'loopspec_rms', 'fusion_sibling']
    assert all(a['mem_fraction_static'] == .7 for a in specs.values())


def test_transfer_checks_never_enter_timing(monkeypatch):
    m = module(monkeypatch)
    spec = next(a for a in m.arms() if a['name'] == 'fusion_sibling_check')
    monkeypatch.setattr(m, 'core_summary', lambda *a, **kw: {
        'spec': spec, 'timing_eligible': True, 'notes': []})
    report = m.summarize({}, [{'metrics': {'q1_sibling_cache_reused': 2}}], None, cap=96)
    assert report['timing_eligible'] is False
    assert report['sibling_cache']['q1_sibling_cache_reused'] == 2
