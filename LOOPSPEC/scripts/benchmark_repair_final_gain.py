"""FINAL-wait calibration, same best Raven tree/K/core and normal EOS.

Audit changes no scheduling. Rank changes ordering within the SAME leaf
budget; gate additionally declines low calibrated gain with distinct-input
probes. Raw text, full IDs and exact-output comparisons are always saved.
"""
from pathlib import Path
import sys

from benchmark_raven_final_work import main as run_work, specs as base_specs
from benchmark_raven_repair_ablation import finalize

FLAG='LOOPSPEC_ORDINARY_REPAIR_FINAL_GAIN'


def specs(model,**kwargs):
    choices=base_specs(model,**kwargs)
    native=next(s for s in choices if s['name']=='loopspec_kernels')
    base=next(s for s in choices if s['name']=='fusion_off')
    if base['env'].get('LOOPSPEC_RAVEN_ORDINARY_REPAIR')!='top2_critical':
        raise ValueError('FINAL gain needs the existing critical repair profile')
    def arm(name,mode):
        return dict(base,name=name,env={**base['env'],FLAG:mode})
    return [native,arm('fusion_reference','off'),
        *[arm('fusion_final_'+mode,mode) for mode in ('audit','rank','gate')],
        arm('fusion_reference_repeat','off')]


def main():
    if '--arms' not in sys.argv:
        sys.argv.extend(['--arms','loopspec_kernels,fusion_reference,fusion_final_audit,'
                        'fusion_final_rank,fusion_final_gate,fusion_reference_repeat'])
    try:
        run_work(spec_builder=specs,scope=__doc__)
    finally:
        if '--root' in sys.argv:
            finalize(Path(sys.argv[sys.argv.index('--root')+1]))


if __name__=='__main__':
    main()
