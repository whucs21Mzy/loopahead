import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS


def benchmark():
    sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
    return importlib.import_module('benchmark_q1_final_prefix')


def test_three_arms_only_change_q1_read_mode_not_tree_schedule_or_kernels():
    specs = benchmark().specs()
    assert specs[0]['arm'] == 'loopspec'
    base = specs[1]
    assert (base['K'], base['second'], base['nodes'], base['depth'], base['gate']) == (8, 16, 8, 6, 2)
    for spec, mode in zip(specs[1:], ('off', 'prompt', 'committed'), strict=True):
        assert spec['env']['LOOPSPEC_RAVEN_Q1_FINAL_PREFIX'] == mode
        assert spec['env']['LOOPSPEC_RAVEN_Q1_FINAL_PREFIX_CAPTURE'] == '1'
        assert spec['env']['LOOPSPEC_RAVEN_Q1_FINAL_PREFIX_CHECK'] == '0'
        assert spec['mode'] == 'online8'  # no private block target path
        assert spec['updates'] == 'q1' and not spec.get('forced')
        assert {k: v for k, v in spec.items() if k not in ('name', 'env')} == {
            k: v for k, v in base.items() if k not in ('name', 'env')}
        assert {k: v for k, v in spec['env'].items() if k != 'LOOPSPEC_RAVEN_Q1_FINAL_PREFIX'} == {
            k: v for k, v in base['env'].items() if k != 'LOOPSPEC_RAVEN_Q1_FINAL_PREFIX'}


def test_new_metrics_and_fixed_state_records_survive_server_log_filter():
    from sglang_recurrent.server.metrics import log_decode_metrics
    from collections import defaultdict
    logs = []
    logger = NS(info=lambda fmt, *args: logs.append(fmt % args))
    stats = defaultdict(int, pipeline_cycles=3,
        q1_final_prefix_published_generated_inputs=2,
        q1_final_prefix_check_records='[{"unchanged": {"other_logits": true}}]')
    log_decode_metrics(logger, 2, .1, stats)
    metrics = json.loads(logs[0].split('generation_metrics ', 1)[1])
    assert metrics['q1_final_prefix_published_generated_inputs'] == 2
    assert json.loads(metrics['q1_final_prefix_check_records'])[0]['unchanged']['other_logits']
