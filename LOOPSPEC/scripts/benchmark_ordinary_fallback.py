"""Four-level Raven fallback depth and bounded narrow continuation ablation.

Keep S32/K8, tree8/depth6/gate2/warmup32, normal EOS and kernel settings.
Compare no q2, q2 at 16, and q2 at 24 in separate matched same-card jobs.
Span2/4 uses the SAME four dormant rows (two roots plus narrow tails).
Span2/8 explicitly adds ordinary compute and must be reported separately.
"""
import argparse
import sys
from pathlib import Path

from benchmark_ordinary_repair import FLAG, finalize, summarize as repair_summary
from benchmark_raven_pipeline_depth import arms as depth_arms
from benchmark_q1_tail_sources import main as run_matched
from sglang_recurrent.loopspec.pipeline import PipelineSchedule

FAMILY = 'raven_pipeline_depth'


def arms(second=16):
    if second not in (None,16,24):
        raise ValueError('four-level fallback depth must be None, 16 or 24')
    _, kernels, base = depth_arms(8)
    schedule = PipelineSchedule(32,8,second//8 if second else None)
    info = dict(total_loops=32,K=8,pipeline_levels=4,q1_loop=8,q2_loop=second,
        final_loop=32,native_lane_bound=schedule.max_rows,fusion_lane_capacity=64)
    choices = [(kernels,'loopspec_kernels','off',1,4),
        (base,'fusion_tree8','off',1,4), (base,'repair_top2_4','top2',1,4),
        (base,'repair_span2_4','top2',2,4), (base,'repair_span2_8','top2',2,8)]
    return [dict(spec,name=name,second=second or 16,q1_only=second is None,schedule=info,
        env={**spec['env'],FLAG:mode,'LOOPSPEC_RAVEN_ORDINARY_REPAIR_SPAN':str(span),
             'LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES':str(leaves),
             # Historical admission ablations must not inherit the new q24
             # lifecycle defaults. Dedicated lifecycle arms override these.
             'LOOPSPEC_RAVEN_ORDINARY_REPAIR_CONTINUATION':'off',
             'LOOPSPEC_RAVEN_ORDINARY_REPAIR_EARLY_SUCCESSORS':'off'})
        for spec,name,mode,span,leaves in choices]


def summarize(status, records, reference, *, cap):
    report = repair_summary(status,records,reference,cap=cap)
    # Replace inherited fixed-q2 notes rather than mislabelling this sweep.
    report['notes'] = [s for s in report['notes'] if not (
        s.startswith('q2 is fixed at absolute loop') or s.startswith('K1 disables'))]
    mode = status['spec']['env'][FLAG]
    for row in records:
        m = row['metrics']
        if mode != 'off' and (m.get('ordinary_repair_q2_unsettled',1) != 0
                or m.get('ordinary_repair_canonical_positions') != m['decode_tokens']
                or m.get('ordinary_repair_root_births',0)+m.get('ordinary_repair_continuation_births',0)
                    != m.get('ordinary_repair_births',0)):
            report['eligible'] = report['timing_eligible'] = False
            report['notes'].append('Canonical/fallback depth accounting did not close.')
    if (mode != 'off' and status['spec']['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_SPAN'] == '2'
            and records and not report['repair'].get('ordinary_repair_continuation_births')):
        report['eligible'] = report['timing_eligible'] = False
        report['notes'].append('Narrow continuation was requested but never executed.')
    report['notes'].append('Four levels and q1=8 stay fixed; only optional q2 depth and bounded ordinary fallback span vary.')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root','--output',dest='root',type=Path,required=True)
    parser.add_argument('--q2-depth',type=int,choices=(0,16,24),default=16)
    local,remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    try:
        run_matched(['--root',str(local.root),*remaining],family=FAMILY,
            arm_builder=lambda:arms(local.q2_depth or None),report_builder=summarize,scope=__doc__)
    finally:
        if (local.root/'summary.json').exists():
            finalize(local.root)


if __name__=='__main__':
    main()
