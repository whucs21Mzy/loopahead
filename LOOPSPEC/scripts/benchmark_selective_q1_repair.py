"""q2=16: reuse bounded computed tree corrections at ordinary repair birth.

Fixed S32/K8, tree8/depth6/gate2, four active dormant repairs, identical
kernels/chat/EOS. Retained correction cache is an explicit storage tradeoff;
no independent forward. Only ordered FINAL authorizes emitted tokens.
"""
from benchmark_early_repair_successors import arms as early_arms
from benchmark_repair_wavefront import summarize as continuation_summary
from benchmark_ordinary_repair import finalize
from benchmark_q1_tail_sources import main as run_matched


def arms():
    previous = early_arms(16)
    common = {'LOOPSPEC_RAVEN_Q1_SIBLING_SCOPE':'repair',
        'LOOPSPEC_RAVEN_Q1_SIBLING_SUFFIX':'0',
        'LOOPSPEC_RAVEN_Q1_SIBLING_CAPACITY':'4',
        'LOOPSPEC_RAVEN_Q1_SIBLING_PER_TREE':'1',
        'LOOPSPEC_RAVEN_Q1_SIBLING_CAUSAL':'0',
        'LOOPSPEC_RAVEN_Q1_SIBLING_REUSE':'0',
        'LOOPSPEC_RAVEN_Q1_SIBLING_CHECK':'0'}
    baseline = dict(previous[0],env={**previous[0]['env'],**common})
    control = dict(previous[1],env={**previous[1]['env'],**common})
    variants = [control]
    for count in (1,2):
        variants.append(dict(control,name=f'repair_computed_{count}',env={**control['env'],
            'LOOPSPEC_RAVEN_Q1_SIBLING_REUSE':'1',
            'LOOPSPEC_RAVEN_Q1_SIBLING_PER_TREE':str(count)}))
    for name,early in (('repair_computed_causal','off'),('repair_computed_causal_spare','spare')):
        variants.append(dict(variants[1],name=name,env={**variants[1]['env'],
            'LOOPSPEC_RAVEN_Q1_SIBLING_CAUSAL':'1',
            'LOOPSPEC_RAVEN_ORDINARY_REPAIR_EARLY_SUCCESSORS':early}))
    spare = variants[-1]
    for name,gain in (('repair_computed_gain_0125','0.0125'),('repair_computed_gain_05','0.05')):
        variants.append(dict(spare,
            name=name,env={**spare['env'],
                'LOOPSPEC_RAVEN_ORDINARY_REPAIR_MIN_GAIN':gain}))
    return [baseline,*variants]


def summarize(status,records,reference,*,cap):
    report = continuation_summary(status,records,reference,cap=cap)
    counters = {k for r in records for k in r['metrics'] if k.startswith('q1_sibling_cache_')}
    report['computed_corrections'] = {k:sum(r['metrics'].get(k,0) for r in records)
        for k in sorted(counters)}
    if status['spec']['env']['LOOPSPEC_RAVEN_Q1_SIBLING_REUSE']=='1':
        for row in records:
            m = row['metrics']
            p = 'q1_sibling_cache_'
            if (m.get(p+'pending',1) or m.get(p+'pending_slots',1)
                    or m.get(p+'unsettled_promotions',1)
                    or m.get(p+'reused',0) != m.get(p+'final_used',0)+m.get(p+'pruned_or_unconsumed',0)):
                report['eligible'] = report['timing_eligible'] = False
                report['notes'].append('Computed correction slot/FINAL ownership did not close.')
            if status['spec']['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_EARLY_SUCCESSORS']!='off' and (
                    m.get('ordinary_repair_early_active_peak',100)>4
                    or m.get('ordinary_repair_early_resident_peak',100)>8):
                report['eligible'] = report['timing_eligible'] = False
                report['notes'].append('Computed causal parking budget exceeded.')
    report['notes'].append('Retains at most four computed corrections, separately from four active repairs; no enlarged tree or independent verifier.')
    return report


def main(argv=None):
    from pathlib import Path
    import argparse,sys
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root','--output',dest='root',type=Path,required=True)
    local,remaining=parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    try:
        run_matched(['--root',str(local.root),*remaining],family='raven_pipeline_depth',
            arm_builder=arms,report_builder=summarize,scope=__doc__)
    finally:
        if (local.root/'summary.json').exists():
            finalize(local.root)


if __name__=='__main__':
    main()
