"""Stable ordinary CORE-K+POST vs the same FINAL-prefix-enabled fusion path.

Raven S32/K8/q2=16, eight tree nodes, depth six, gate two; official chat and
normal EOS. Capture the SAME composite graphs in both fusion arms. No padding,
budget, repair, precision, sampling, recurrence or KV changes. Diagnostics
restore the exact state/slot reservation before comparing logits/hidden/KV.
Full outputs and same-GPU native LoopSpec controls are retained.
"""
from collections import Counter
import json

from audit_raven_long_repair import check_ownership
from benchmark_q1_final_prefix import (
    specs as previous_specs, summarize as previous_summary, main as run_controlled,
)

FLAG = 'LOOPSPEC_RAVEN_STABLE_WAVEFRONT'


def specs():
    old = previous_specs()
    native = dict(old[0], env={**old[0]['env'], FLAG: 'off', FLAG + '_CAPTURE': '0', FLAG + '_CHECK': '0'})
    base = old[-1]
    common = {**base['env'], FLAG + '_CAPTURE': '1', FLAG + '_CHECK': '0', FLAG + '_MAX_WIDTH': '8'}
    return [native, *[dict(base, name='stable_' + mode, env={**common, FLAG: mode})
                     for mode in ('off', 'graph')]]


def summarize(spec, records, reference, *, diagnostic=False):
    report = previous_summary(spec, records, reference, diagnostic=diagnostic)
    totals = Counter()
    checks = []
    for row in records:
        m = row['metrics']
        check_ownership(m, fusion=spec['arm'] == 'fusion', anchored=False)
        assert m.get('stable_wavefront_unconsumed', 0) == 0
        assert m.get('stable_wavefront_cycles', 0) == m.get('stable_wavefront_consumed_posts', 0)
        assert m.get('stable_wavefront_cycles', 0) == m.get('stable_wavefront_graph_launches_saved', 0)
        assert m.get('stable_wavefront_attempts', 0) == m.get('stable_wavefront_cycles', 0) + m.get('stable_wavefront_fallbacks', 0)
        totals.update({k: v for k, v in m.items() if isinstance(v, (int, float))})
        checks.extend(json.loads(m.get('stable_wavefront_check_records', '[]')))
    if spec['env'][FLAG] == 'graph':
        assert totals['stable_wavefront_cycles'] > 0, 'fast path never consumed'
    if diagnostic:
        assert checks and all(r['finite'] and not any(r['errors'].values())
                              and all(r['unchanged'].values()) for r in checks)
    report.update(ownership_closed=True,
        actual_core_batches=(totals['ordinary_core_model_batches']
            + spec['K'] * totals['q1_total_forward_passes'] - totals['joint_core_model_batches_saved']),
        stable_counters={k: v for k, v in totals.items() if k.startswith('stable_wavefront_')},
        fixed_state_stable_checks=checks,
        grouped_extra_tokens=totals['q1_tree_continuous_grouped_extra_tokens'],
        empty_cycles=totals['q1_tree_continuous_no_commit_cycles'])
    return report


def diagnostic(spec):
    return dict(spec, name='stable_graph_diagnostic', env={**spec['env'], FLAG + '_CHECK': '1'})


if __name__ == '__main__':
    run_controlled(arm_builder=specs, report_builder=summarize, diagnostic_builder=diagnostic,
                   scope=__doc__, family='raven_stable_wavefront')
