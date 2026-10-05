import sys
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from benchmark_q1_state_reuse import specs, FLAG


def test_only_reuse_switch_changes_in_three_fusion_controls():
    arms = specs()
    assert [a['env'][FLAG] for a in arms] == ['off', 'off', 'store', 'reuse']
    first = arms[1]
    for arm in arms[2:]:
        assert {k:v for k,v in arm.items() if k not in ('env', 'name')} == {
            k:v for k,v in first.items() if k not in ('env', 'name')}
        assert {k:v for k,v in arm['env'].items() if k != FLAG} == {
            k:v for k,v in first['env'].items() if k != FLAG}


def test_state_metrics_are_not_silently_filtered_from_server_logs():
    from sglang_recurrent.server.metrics import log_decode_metrics
    rows = []
    stats = Counter(pipeline_cycles=4, q1_state_reuse_reused=2,
                    q1_state_reuse_avoided_core_row_iterations=16,
                    q1_state_reuse_shared_leases=0, q1_state_reuse_pending_slots=0)
    log_decode_metrics(SimpleNamespace(info=lambda fmt, value: rows.append(json.loads(value))),
                       3, .2, stats)
    for key, value in stats.items():
        assert rows[0][key] == value


def test_larger_capacity_control_changes_only_capacity_in_all_fusion_arms():
    for a, b in zip(specs(8), specs(32), strict=True):
        assert {k:v for k,v in a.items() if k != 'env'} == {k:v for k,v in b.items() if k != 'env'}
        assert {k:v for k,v in a['env'].items() if k != 'LOOPSPEC_RAVEN_Q1_STATE_CAPACITY'} == {
            k:v for k,v in b['env'].items() if k != 'LOOPSPEC_RAVEN_Q1_STATE_CAPACITY'}
