"""Raven block rejection-aware alternatives, fixed q1 tree and four-row budget.

Isolate loss weighting (top2), rank3 coverage, and deeper narrow continuation.
All rows use normal causal graphs and ordered FINAL authorization. No extra
target/block/private verifier; official chat, normal EOS and full-ID checks.
"""
import argparse
import sys
from pathlib import Path

from benchmark_ordinary_prewarm import arms as prewarm_arms, summarize as prewarm_summary
from benchmark_ordinary_repair import FLAG, finalize
from benchmark_q1_tail_sources import main as run_matched


def arms(second=16):
    previous=prewarm_arms(second)
    control=next(s for s in previous if s['name']==('repair_critical_10' if second is None
                                                  else 'repair_critical_025'))
    control=dict(control,name='repair_selective_default')
    variants=[control]
    for name,rank,weight,span in (('block_top2_loss0',2,0,2),
        ('block_top2_loss1',2,1,2),('block_top3_loss1',3,1,2),('block_top3_span3',3,1,3)):
        variants.append(dict(control,name=name,env={**control['env'],FLAG:'block_critical',
            'LOOPSPEC_RAVEN_ORDINARY_REPAIR_RANK':str(rank),
            'LOOPSPEC_RAVEN_ORDINARY_REPAIR_LOSS_WEIGHT':str(weight),
            'LOOPSPEC_RAVEN_ORDINARY_REPAIR_SPAN':str(span)}))
    return [previous[0],previous[1],*variants]


def summarize(status,records,reference,*,cap):
    block=status['spec']['env'][FLAG]=='block_critical'
    checked=status
    if block:
        checked={**status,'spec':{**status['spec'],'env':{**status['spec']['env'],
            FLAG:'top2_critical','LOOPSPEC_RAVEN_ORDINARY_REPAIR_SPAN':'2'}}}
    report=prewarm_summary(checked,records,reference,cap=cap)
    report['spec']=status['spec']
    for row in records:
        m=row['metrics']
        if status['spec']['env'][FLAG]!='off' and (
                m.get('ordinary_repair_rejection_unsettled',1)!=0
                or m.get('ordinary_repair_rejection_selected_events',0)!=
                    m.get('ordinary_repair_rejection_selected_finalized',0)
                    +m.get('ordinary_repair_rejection_selected_censored',0)):
            report['eligible']=report['timing_eligible']=False
            report['notes'].append('Rejection continuation wait accounting did not close.')
        if block and (m.get('ordinary_repair_block_unsettled',1)!=0
                or m.get('ordinary_repair_block_births')!=m.get('ordinary_repair_births')
                or m.get('ordinary_repair_block_final_used')!=m.get('ordinary_repair_final_used')
                or m.get('ordinary_repair_block_births')!=m.get('ordinary_repair_block_final_used',0)
                    +m.get('ordinary_repair_block_pruned_or_unconsumed',0)):
            report['eligible']=report['timing_eligible']=False
            report['notes'].append('Block alternative ownership accounting did not close.')
    report['notes'].extend([
        'Loss weighting estimates live own-q1 suffix row-iterations, NOT measured GPU time or recovered work.',
        'Repair rank3 is an ordinary full-prefix alternative input, not a larger attention tree.',
        'Selected-root wait sums include overlapping waits and are not additive GPU/empty-cycle latency.',
    ])
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root','--output',dest='root',type=Path,required=True)
    parser.add_argument('--q2-depth',type=int,choices=(0,16,24),default=16)
    local,remaining=parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    try:
        run_matched(['--root',str(local.root),*remaining],family='raven_pipeline_depth',
            arm_builder=lambda:arms(local.q2_depth or None),report_builder=summarize,scope=__doc__)
    finally:
        if (local.root/'summary.json').exists():
            finalize(local.root)


if __name__=='__main__':
    main()
