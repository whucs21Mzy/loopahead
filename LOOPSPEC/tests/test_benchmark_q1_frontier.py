import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from benchmark_raven_q1_frontier import arms, FLAG, RECORDS, counters
import benchmark_raven_q1_frontier as benchmark


def test_frontier_changes_only_read_only_instrumentation():
    for timing_only in (False, True):
        baseline, control, shadow, frontier = arms(timing_only=timing_only)
        assert control['nodes'] == 8 and control['depth'] == 6 and control['K'] == 8
        assert {k: v for k, v in frontier.items() if k not in ('env', 'name')} == {
            k: v for k, v in shadow.items() if k not in ('env', 'name')}
        assert {k: v for k, v in frontier['env'].items() if k != FLAG} == {
            k: v for k, v in shadow['env'].items() if k != FLAG}
        assert frontier['env'][RECORDS] == str(int(not timing_only))
        assert frontier['env']['LOOPSPEC_Q1_TREE_CONTEXT_WITNESS'] == 'shadow'
        assert frontier['env']['LOOPSPEC_Q1_TREE_NATIVE_TAIL_STEPS'] == '0'


def test_aggregate_ignores_record_arrays():
    prefix = 'q1_tree_coverage_frontier_'
    assert counters([{'metrics': {prefix + 'calls': 2, prefix + 'records': [{}]}}]) == {prefix + 'calls': 2}


def test_natural_eos_before_tree_warmup_is_valid_zero_exposure(monkeypatch):
    monkeypatch.setattr(benchmark, 'witness_summary', lambda *a, **kw:
        dict(eligible=True, timing_eligible=True, notes=[]))
    status = {'spec': {'env': {FLAG: '1'}}}
    rows = [{'metrics': {'q1_tree_calls': 0, benchmark.PREFIX + 'pending': 0}}]
    report = benchmark.summarize(status, rows, None, cap=384)
    assert report['eligible'] and not report['timing_eligible']
