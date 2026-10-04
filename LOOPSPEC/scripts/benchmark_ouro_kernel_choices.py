"""Bounded normal-EOS kernel A/B with the identical 16-node draft strategy."""
import argparse
import json
from pathlib import Path

from benchmark_ouro_joint_core import arms as core_arms, main as core_main
from benchmark_ouro_projection import export_outputs


def arms():
    choices = {x['name']: x for x in core_arms()}
    # Preserve this historical ablation's explicit unfused baseline even
    # after normal serving makes SiLU fusion the default.
    base = {**choices['joint_joined'], 'env': {**choices['joint_joined']['env'],
        'LOOPSPEC_OURO_FUSED_SILU': '0'}}
    def choice(name, policy='off', silu=False):
        return {**base, 'name': name, 'env': {**base['env'],
            'LOOPSPEC_OURO_PROJECTION_KERNEL': policy,
            'LOOPSPEC_OURO_FUSED_SILU': str(int(silu))}}
    control = {**choices['loopspec'], 'env': {**choices['loopspec']['env'],
        'LOOPSPEC_OURO_FUSED_SILU': '0'}}
    return [control, base, choice('joint_qkv', 'qkv'),
        choice('joint_qo', 'qo'), choice('joint_balanced', 'balanced'),
        choice('joint_silu', silu=True), choice('joint_qkv_silu', 'qkv', True),
        choice('joint_balanced_silu', 'balanced', True)]


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', '--output', dest='root', type=Path, required=True)
    args, _ = parser.parse_known_args()
    try: core_main(arm_builder=arms)
    finally:
        if args.root.exists(): export_outputs(args.root, require_parity=False)
    records = json.loads((args.root/'model_outputs.json').read_text())
    reference = {(r['round'],r['prompt_id']): r for r in records if r['arm']=='joint_joined'}
    rows = []
    for report in json.loads((args.root/'summary.json').read_text()):
        arm_records = [r for r in records if r['arm']==report['name']]
        exact = bool(reference) and all((r['round'],r['prompt_id']) in reference and
            r['output_ids']==reference[(r['round'],r['prompt_id'])]['output_ids'] and
            r['prompt_token_ids']==reference[(r['round'],r['prompt_id'])]['prompt_token_ids'] for r in arm_records)
        rows.append(dict(name=report['name'],tok_s=report['tok_s'],
            cycles=sum(r['metrics']['pipeline_cycles'] for r in arm_records),
            core_batches=report['actual_core_model_batches'],
            ids_exact_vs_joined=exact, requests=len(arm_records)))
    (args.root/'kernel_choice_summary.json').write_text(json.dumps(rows, indent=2))


if __name__=='__main__': main()
