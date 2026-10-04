"""q2-on repair continuation: fixed tree8/depth6 and ordinary four-level graphs.

OFF preserves the selective repair control. KEEP restores exact saved readouts
including pending FINAL rows. CACHED also admits existing q1 cache suffixes into
ordinary remaining loops with one shared six-row birth budget. No new verifier.
Official chat, normal EOS, fresh same-card LoopSpec reference and full-ID parity.
"""
import argparse
import sys
from pathlib import Path

from benchmark_ordinary_block_repair import arms as previous_arms, summarize as previous_summary
from benchmark_ordinary_repair import finalize
from benchmark_q1_tail_sources import main as run_matched


FLAG = 'LOOPSPEC_RAVEN_ORDINARY_REPAIR_CONTINUATION'


def arms(second=24):
    previous = previous_arms(second)
    baseline = dict(previous[0], env={**previous[0]['env'], FLAG: 'off',
        'LOOPSPEC_OURO_ORDINARY_CAUSAL_WIDE': '0'})
    control = next(s for s in previous if s['name'] == 'repair_selective_default')
    control = dict(control, env={**control['env'], FLAG: 'off',
        'LOOPSPEC_OURO_ORDINARY_CAUSAL_WIDE': '0',
        'LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS': '6'})
    return [baseline, control, *[dict(control, name='repair_continuation_' + mode,
        env={**control['env'], FLAG: mode}) for mode in ('keep', 'cached')]]


def summarize(status, records, reference, *, cap):
    report = previous_summary(status, records, reference, cap=cap)
    enabled = status['spec']['env'][FLAG] != 'off'
    for row in records:
        if not enabled:
            continue
        m = row['metrics']
        prefix = 'ordinary_repair_wavefront_'
        owners = sum(m.get(prefix + k, 0) for k in ('q2_roots', 'final_roots', 'followed_rows'))
        settled = sum(m.get(prefix + k, 0) for k in ('final_used', 'pruned_or_censored'))
        if m.get(prefix + 'unsettled', 1) != 0 or owners != settled:
            report['eligible'] = report['timing_eligible'] = False
            report['notes'].append('Repair continuation FINAL ownership did not close.')
    if enabled and not any(r['metrics'].get('ordinary_repair_wavefront_q2_roots', 0)
                           for r in records):
        report['eligible'] = report['timing_eligible'] = False
        report['notes'].append('No q2-selected repair root actually exercised continuation.')
    report['notes'].extend([
        'q2 selects speculative inputs; only ordered FINAL can accept output tokens.',
        'KEEP never restarts progressed rows or replays pending FINAL.',
        'CACHED installs only already verified cache nodes into exact uncomputed inputs.',
        'The six-row cached-birth budget is shared across all roots, not per repair branch.',
    ])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', '--output', dest='root', type=Path, required=True)
    parser.add_argument('--q2-depth', type=int, choices=(16, 24), default=24)
    local, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    try:
        run_matched(['--root', str(local.root), *remaining], family='raven_pipeline_depth',
            arm_builder=lambda: arms(local.q2_depth), report_builder=summarize, scope=__doc__)
    finally:
        if (local.root / 'summary.json').exists():
            finalize(local.root)


if __name__ == '__main__':
    main()
