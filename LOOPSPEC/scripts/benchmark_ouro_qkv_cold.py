"""One-pass QKV vs legacy, cold real operands and complete joined core."""
import argparse
import json
from pathlib import Path

from benchmark_ouro_joint_core import arms as core_arms,main as core_main
from benchmark_ouro_projection import export_outputs


def arms(root):
    choices = {spec['name']:spec for spec in core_arms()}
    base = choices['joint_joined']
    def qkv(name,single):
        return {**base,'name':name,'env':{**base['env'],
            'LOOPSPEC_OURO_PROJECTION_KERNEL':'qkv','LOOPSPEC_OURO_QKV_SINGLE_PASS':str(int(single))}}
    probe = {**base,'name':'joint_qkv_core_probe','env':{**base['env'],
        'LOOPSPEC_OURO_QKV_CORE_PROBE_DIR':str(root.resolve()/'qkv_core_probe')}}
    # SiLU's flag is deliberately absent: exercise the new serving default in
    # EVERY arm. Projection policy still defaults off in normal serving.
    return [choices['loopspec'],base,qkv('joint_qkv_legacy',False),qkv('joint_qkv_single',True),probe]


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root','--output',dest='root',type=Path,required=True)
    args,_ = parser.parse_known_args()
    completed=False
    try:
        core_main(arm_builder=lambda:arms(args.root))
        completed=True
    finally:
        if args.root.exists():
            export_outputs(args.root,require_parity=completed,diagnostic_arm='joint_qkv_core_probe')
    rows=json.loads((args.root/'model_outputs.json').read_text())
    reference={(r['round'],r['prompt_id']):r for r in rows if r['arm']=='joint_joined'}
    reports=[]
    for report in json.loads((args.root/'summary.json').read_text()):
        records=[r for r in rows if r['arm']==report['name']]
        exact=bool(reference and records) and all((r['round'],r['prompt_id']) in reference and
            r['output_ids']==reference[(r['round'],r['prompt_id'])]['output_ids'] and
            r['prompt_token_ids']==reference[(r['round'],r['prompt_id'])]['prompt_token_ids'] for r in records)
        reports.append(dict(name=report['name'],tok_s=report['tok_s'],ids_exact_vs_joined=exact,
            diagnostic_only=report['name']=='joint_qkv_core_probe',
            cycles=sum(r['metrics']['pipeline_cycles'] for r in records),
            core_batches=report['actual_core_model_batches'],requests=len(records)))
    (args.root/'qkv_summary.json').write_text(json.dumps(reports,indent=2))
    probe=json.loads((args.root/'qkv_core_probe/qkv_cold_core.json').read_text())
    if len(probe['widths'])!=3 or not all(w['live_state_restored_exact'] for w in probe['widths']):
        raise RuntimeError('incomplete/unsafe QKV cold core probe')
    profiles={p['name']:p for p in probe['profiles']}
    if profiles['qkv_legacy']['kernel_calls']!=2 or profiles['qkv_single']['kernel_calls']!=1:
        raise RuntimeError('QKV single-pass failed to remove a GPU kernel')


if __name__=='__main__': main()
