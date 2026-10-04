import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('benchmark_repair_wavefront',
                                            SCRIPTS / 'benchmark_repair_wavefront.py')
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


@pytest.mark.parametrize('second', [16, 24])
def test_continuation_sweep_fixes_tree_budget_q2_and_kernels(second):
    baseline, control, keep, cached = bench.arms(second)
    assert baseline['arm'] == 'loopspec'
    for arm in (baseline, control, keep, cached):
        assert arm['second'] == second and not arm['q1_only']
        assert arm['schedule']['total_loops'] == 32 and arm['schedule']['K'] == 8
        assert arm['env']['LOOPSPEC_OURO_ORDINARY_CAUSAL_WIDE'] == '0'
    assert control['env'][bench.FLAG] == 'off'
    for candidate, mode in ((keep, 'keep'), (cached, 'cached')):
        changed = {k for k in control['env'] if control['env'][k] != candidate['env'][k]}
        assert changed == {bench.FLAG} and candidate['env'][bench.FLAG] == mode
        assert candidate['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES'] == '4'
        assert candidate['env']['LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS'] == '6'
