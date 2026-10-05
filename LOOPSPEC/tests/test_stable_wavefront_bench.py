import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from collections import defaultdict


def benchmark():
    sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
    return importlib.import_module('benchmark_stable_wavefront')


def test_off_vs_graph_captures_identical_shapes_and_only_changes_fast_path():
    specs = benchmark().specs()
    assert specs[0]['arm'] == 'loopspec'
    assert specs[0]['env']['LOOPSPEC_RAVEN_Q1_FINAL_PREFIX'] == 'off'
    base = specs[1]
    flag = 'LOOPSPEC_RAVEN_STABLE_WAVEFRONT'
    for spec, mode in zip(specs[1:], ('off', 'graph'), strict=True):
        assert spec['env'][flag] == mode
        assert spec['env'][flag + '_CAPTURE'] == '1'
        assert spec['env'][flag + '_CHECK'] == '0'
        assert spec['env']['LOOPSPEC_RAVEN_Q1_FINAL_PREFIX'] == 'committed'
        assert (spec['K'], spec['nodes'], spec['depth'], spec['gate']) == (8, 8, 6, 2)
        assert {k: v for k, v in spec.items() if k not in ('name', 'env')} == {
            k: v for k, v in base.items() if k not in ('name', 'env')}
        assert {k: v for k, v in spec['env'].items() if k != flag} == {
            k: v for k, v in base['env'].items() if k != flag}
    diagnostic = benchmark().diagnostic(specs[-1])
    assert diagnostic['env'][flag + '_CHECK'] == '1'
    assert diagnostic['env']['LOOPSPEC_RAVEN_Q1_FINAL_PREFIX_CHECK'] == '0'


def test_fast_path_metrics_and_isolation_records_survive_server_log_filter():
    from sglang_recurrent.server.metrics import log_decode_metrics
    logs = []
    stats = defaultdict(int, pipeline_cycles=3, stable_wavefront_cycles=2,
                        stable_wavefront_check_records='[{"errors":{"kv":0.0}}]')
    log_decode_metrics(NS(info=lambda fmt, *args: logs.append(fmt % args)), 2, .1, stats)
    record = json.loads(logs[0].split('generation_metrics ', 1)[1])
    assert record['stable_wavefront_cycles'] == 2
    assert json.loads(record['stable_wavefront_check_records'])[0]['errors']['kv'] == 0
