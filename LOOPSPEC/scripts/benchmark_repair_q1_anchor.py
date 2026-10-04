"""Re-expand selected repairs from complete-context own-q1 and real bonus.

Keep Raven S32/K8/q2=16, tree8/depth6/gate2 and existing repair/cache caps.
The anchor is not replayed; only its fresh successor enters joint tree/core
work. Separate anchor scheduling from cached multi-input birth. Official
chat, normal EOS and a fresh same-card full-output-ID reference are required.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys

from benchmark_boundary_repair import summarize as previous_summary
from benchmark_first_rejection_repair import arms as previous_arms
from benchmark_ordinary_repair import finalize
from benchmark_q1_tail_sources import main as run_matched

FLAG = 'LOOPSPEC_Q1_TREE_COMPUTED_ANCHOR'
CONTINUATION = 'LOOPSPEC_RAVEN_ORDINARY_REPAIR_CONTINUATION'


def arms(*, diagnostic=False, mem_fraction=0.60):
    old = previous_arms(diagnostic=diagnostic)
    native = dict(old[0], env={**old[0]['env'], FLAG: 'off'})
    base = next(s for s in old if s['name'] == 'repair_first_control')
    control = dict(base, env={**base['env'], FLAG: 'off',
        'LOOPSPEC_Q1_TREE_SURVIVAL_RECORDS': '1' if diagnostic else '0'})
    anchor = dict(control, name='repair_anchor_selected', env={**control['env'], FLAG: 'repair'})
    cached_control = dict(control, name='repair_cached_control',
                          env={**control['env'], CONTINUATION: 'cached'})
    cached = dict(anchor, name='repair_anchor_cached',
                  env={**anchor['env'], CONTINUATION: 'cached'})
    early = dict(anchor, name='repair_anchor_early',
                 env={**anchor['env'], FLAG: 'repair_early'})
    early_cached = dict(early, name='repair_anchor_early_cached',
                        env={**early['env'], CONTINUATION: 'cached'})
    # Keep the known-working allocation on an EXCLUSIVE 24 GB card. Raising
    # the static fraction crowds out joint graph capture; a busy device must
    # be rejected, not compensated with a larger KV budget. All arms agree.
    return [dict(s, mem_fraction_static=mem_fraction)
            for s in (native, control, anchor, cached_control, cached, early, early_cached)]


def summarize(status, records, reference, *, cap):
    report = previous_summary(status, records, reference, cap=cap)
    totals = Counter()
    for row in records:
        totals.update({k: v for k, v in row['metrics'].items()
                       if k.startswith('q1_tree_anchor_') and not k.endswith('_records')})
    report['repair_anchor'] = dict(totals)
    if status['spec']['env'].get(FLAG) in ('repair', 'repair_early'):
        if not totals['q1_tree_anchor_repair_launches']:
            report['eligible'] = report['timing_eligible'] = False
            report['notes'].append('No checked selected repair q1 anchor was consumed.')
        for row in records:
            m = row['metrics']
            p = 'q1_tree_anchor_repair_survival_'
            if (m.get(p + 'unsettled', 1) or m.get(p + 'calls', 0) != sum(
                    m.get(p + k, 0) for k in ('complete', 'ancestor_lost', 'suffix_lost', 'censored'))):
                report['eligible'] = report['timing_eligible'] = False
                report['notes'].append('Repair expansion FINAL/censor ownership did not close.')
    report['notes'].extend([
        'Anchors are not new GPU rows; the real bonus is verified under its OWN complete input context.',
        'Mandatory successor roots and guessed nonroots are reported separately; acceptance is not a saved pipeline cycle.',
        'Selected mode never expands dormant/parked repair alternatives, rewinds a progressed row or changes FINAL/KV authority.',
    ])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', '--output', dest='root', type=Path, required=True)
    parser.add_argument('--diagnostic', action='store_true')
    parser.add_argument('--mem-fraction', type=float, default=0.60)
    local, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    try:
        run_matched(['--root', str(local.root), *remaining], family='raven_pipeline_depth',
                    arm_builder=lambda: arms(diagnostic=local.diagnostic, mem_fraction=local.mem_fraction),
                    report_builder=summarize, scope=__doc__)
    finally:
        if (local.root / 'summary.json').exists():
            finalize(local.root)


if __name__ == '__main__':
    main()
