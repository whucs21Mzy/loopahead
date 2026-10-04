"""Gate only aligned repair work with q2 candidates, never q2 automaton updates.

Separate the q2 readback tax from scheduling. All variants retain q1-only
automaton updates, tree8/depth6/gate2 and existing active/cache budgets.
"""
import argparse
from pathlib import Path
import sys

from benchmark_boundary_repair import FLAG, arms as boundary_arms,summarize
from benchmark_ordinary_repair import finalize
from benchmark_q1_tail_sources import main as run_matched

READBACK='LOOPSPEC_RAVEN_REPAIR_Q2_READBACK'
SUPPORT='LOOPSPEC_RAVEN_REPAIR_BOUNDARY_Q2_SUPPORT'


def arms(*,diagnostic=False):
    previous=boundary_arms(diagnostic=diagnostic)
    native=dict(previous[0],env={**previous[0]['env'],READBACK:'0',SUPPORT:'0'})
    control=dict(previous[1],env={**previous[1]['env'],READBACK:'0',SUPPORT:'0'})
    readback=dict(control,name='repair_q2_readback_control',env={**control['env'],READBACK:'1'})
    aligned=dict(readback,name='repair_boundary_unfiltered',env={**readback['env'],FLAG:'aligned'})
    variants=[dict(aligned,name=f'repair_boundary_supported{n}',env={**aligned['env'],SUPPORT:str(n)})
              for n in (2,4)]
    return [native,control,readback,aligned,*variants]


def main(argv=None):
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root','--output',dest='root',type=Path,required=True)
    parser.add_argument('--diagnostic',action='store_true')
    args,remaining=parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    try:
        run_matched(['--root',str(args.root),*remaining],family='raven_pipeline_depth',
            arm_builder=lambda:arms(diagnostic=args.diagnostic),report_builder=summarize,scope=__doc__)
    finally:
        if (args.root/'summary.json').exists():
            finalize(args.root)


if __name__=='__main__':
    main()
