"""Concrete repair heads and separately measured actual-width marginal K cost.

Same S/K/tree/kernels/normal EOS in every production arm. Diagnostics are
NEVER throughput results. Raw model text and complete IDs are always saved.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from benchmark_raven_final_work import main as run_work, specs as base_specs
from benchmark_raven_repair_ablation import finalize

HEAD='LOOPSPEC_ORDINARY_REPAIR_HEAD'
FINAL='LOOPSPEC_ORDINARY_REPAIR_FINAL_GAIN'
PROFILE='LOOPSPEC_ORDINARY_REPAIR_MARGIN_PROFILE'
DIR='LOOPSPEC_ORDINARY_REPAIR_MARGIN_DIR'


def specs(model,*,profile=None,diagnostic=None,**kwargs):
    choices=base_specs(model,**kwargs)
    native=next(s for s in choices if s['name']=='loopspec_kernels')
    base=next(s for s in choices if s['name']=='fusion_off')
    if base['env'].get('LOOPSPEC_RAVEN_ORDINARY_REPAIR')!='top2_critical':
        raise ValueError('specific head experiment needs the existing critical repair profile')
    def variant(name,env):
        return dict(base,name=name,env={**base['env'],**env})
    if diagnostic is not None:
        return [native,variant('fusion_margin_diagnostic',{DIR:str(Path(diagnostic).resolve()),
            'LOOPSPEC_ORDINARY_REPAIR_MARGIN_LIMIT':'64'})]
    if profile is None:
        raise ValueError('a separately measured actual-width profile is required')
    common={PROFILE:str(Path(profile).resolve()),'LOOPSPEC_ORDINARY_REPAIR_HEAD_RECORDS':'1'}
    return [native,variant('fusion_reference',{}),
        variant('fusion_class_gate',{FINAL:'gate'}),
        variant('fusion_head_audit',{**common,FINAL:'audit',HEAD:'audit'}),
        variant('fusion_head_lead',{**common,FINAL:'gate',HEAD:'lead'}),
        variant('fusion_head_net',{**common,FINAL:'gate',HEAD:'net'}),
        variant('fusion_reference_repeat',{})]


def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--cost-profile',type=Path)
    p.add_argument('--cost-diagnostic',action='store_true')
    local,remaining=p.parse_known_args()
    if local.cost_diagnostic==bool(local.cost_profile):
        p.error('choose exactly one of --cost-diagnostic/--cost-profile')
    frozen=local.cost_profile.read_bytes() if local.cost_profile else None
    sys.argv=[sys.argv[0],'--root',str(local.root),*remaining]
    if '--arms' not in sys.argv:
        sys.argv.extend(['--arms','loopspec_kernels,fusion_margin_diagnostic'
            if local.cost_diagnostic else 'loopspec_kernels,fusion_reference,fusion_class_gate,'
            'fusion_head_audit,fusion_head_lead,fusion_head_net,fusion_reference_repeat'])
    def builder(model,**kwargs):
        if frozen is not None and local.cost_profile.read_bytes()!=frozen:
            raise RuntimeError('marginal profile changed during benchmark')
        return specs(model,profile=local.cost_profile,
            diagnostic=local.root/'marginal_probe' if local.cost_diagnostic else None,**kwargs)
    try:
        run_work(spec_builder=builder,scope=__doc__)
    finally:
        summary=local.root/'summary.json'
        if summary.exists():
            if local.cost_diagnostic:
                rows=json.loads(summary.read_text())
                for row in rows:
                    if row['name'].startswith('fusion_'):
                        row.update(diagnostic_only=True,timing_eligible=False,tok_s=None)
                        if 'validated_output' in row:row['validated_output']['tok_s']=None
                summary.write_text(json.dumps(rows,indent=2))
            else:
                if local.cost_profile.read_bytes()!=frozen:
                    raise RuntimeError('marginal profile changed during benchmark')
                (local.root/'frozen_marginal_profile.json').write_bytes(frozen)
                manifest=local.root/'manifest.json'
                data=json.loads(manifest.read_text())
                data['marginal_profile_sha256']=hashlib.sha256(frozen).hexdigest()
                manifest.write_text(json.dumps(data,indent=2))
                finalize(local.root)


if __name__=='__main__':main()
