"""Huginn real q1 state reuse: off vs capture-only vs actual reuse.

Same GPU, official chat, normal EOS, S32/K8/q2=16 and fixed tree8/d6/gate2.
The store control retains identical snapshots/KV leases without promoting a
consumer. Preserve every output ID and real core-work/ownership counter.
No private verifier or recurrence/precision change. No GPU 6.
"""
from collections import Counter

from benchmark_q1_final_prefix import specs as previous_specs, summarize as previous_summary, main

FLAG = 'LOOPSPEC_RAVEN_Q1_STATE_REUSE'


def specs(capacity=8):
    previous = previous_specs()
    native = dict(previous[0], env={**previous[0]['env'], FLAG: 'off',
        'LOOPSPEC_RAVEN_STABLE_WAVEFRONT': 'off',
        'LOOPSPEC_RAVEN_STABLE_WAVEFRONT_CAPTURE': '0'})
    base = previous[-1]
    common = {**base['env'], 'LOOPSPEC_RAVEN_STABLE_WAVEFRONT': 'off',
        'LOOPSPEC_RAVEN_STABLE_WAVEFRONT_CAPTURE': '0',
        'LOOPSPEC_RAVEN_Q1_STATE_CAPACITY': str(capacity), 'LOOPSPEC_RAVEN_Q1_STATE_CHECK': '0'}
    return [native, *[dict(base, name='q1_state_' + mode,
        env={**common, FLAG: mode}) for mode in ('off', 'store', 'reuse')]]


def summarize(spec, records, reference, *, diagnostic=False):
    report = previous_summary(spec, records, reference, diagnostic=diagnostic)
    totals = Counter()
    for row in records:
        totals.update({k:v for k,v in row['metrics'].items() if isinstance(v, (int, float))})
        for key in ('pending', 'pending_slots', 'unsettled_promotions', 'shared_leases'):
            if spec['env'][FLAG] != 'off':
                assert 'q1_state_reuse_' + key in row['metrics'], ('missing q1 state telemetry', key)
            assert row['metrics'].get('q1_state_reuse_' + key, 0) == 0, ('q1 lease leak', key)
    if spec['env'][FLAG] != 'off':
        assert totals['q1_state_reuse_stored'] > 0, 'q1 state producer never executed'
    work = totals['recurrent_rows'] + spec['K'] * totals['q1_tree_target_rows']
    report.update(actual_core_row_iterations=work,
        core_row_iterations_per_final_token=work/totals['decode_tokens'] if totals['decode_tokens'] else None,
        actual_core_batches=totals['ordinary_core_model_batches']
            + spec['K']*totals['q1_total_forward_passes'] - totals['joint_core_model_batches_saved'],
        grouped_extra_tokens=totals['q1_tree_continuous_grouped_extra_tokens'],
        empty_cycles=totals['q1_tree_continuous_no_commit_cycles'],
        reuse_counters={k:v for k,v in totals.items() if k.startswith('q1_state_reuse_')})
    return report


if __name__ == '__main__':
    main(arm_builder=specs, report_builder=summarize, scope=__doc__, family='raven_q1_state_reuse')
