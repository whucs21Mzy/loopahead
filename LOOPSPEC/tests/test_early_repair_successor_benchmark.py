import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('benchmark_early_repair_successors',
    SCRIPTS / 'benchmark_early_repair_successors.py')
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


@pytest.mark.parametrize('second', [16, 24])
def test_early_compute_sweep_changes_only_explicit_scheduling_flag(second):
    baseline, control, spare, tails = bench.arms(second)
    assert baseline['arm'] == 'loopspec' and baseline['env'][bench.FLAG] == 'off'
    for arm in (baseline, control, spare, tails):
        assert arm['schedule']['K'] == 8 and arm['second'] == second
        assert not arm['q1_only']
    for candidate, mode in ((spare, 'spare'), (tails, 'tails')):
        assert {k for k in control['env'] if control['env'][k] != candidate['env'][k]} == {bench.FLAG}
        assert candidate['env'][bench.FLAG] == mode
        assert candidate['nodes'] == 8 and candidate['depth'] == 6
        assert candidate['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_CONTINUATION'] == 'keep'
        assert candidate['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES'] == '4'
