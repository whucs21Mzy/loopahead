"""Fixed-state core-width diagnostic plus separate normal-EOS output controls.

Three arms: fresh LoopSpec, ordinary joined core timing, and diagnostic joined
core. The last arm's TPS is not eligible. Preserve model text and all token IDs.
"""
import argparse
import json
import os
from pathlib import Path

from benchmark_ouro_joint_core import arms as core_arms, main as core_main


def arms(root):
    choices = {spec['name']: spec for spec in core_arms()}
    base = choices['joint_joined']
    probe = {**base, 'name': 'joint_fixed_probe', 'env': {**base['env'],
        'LOOPSPEC_OURO_CORE_PROBE_DIR': str(root.resolve()/'fixed_core_probe'),
        'LOOPSPEC_OURO_CORE_PROBE_REPEATS': '12',
        'LOOPSPEC_OURO_CORE_PROBE_PROFILE': os.environ.get('ECHO_OURO_LATENCY_PROFILE', '0')}}
    return [choices['loopspec'], base, probe]


def export_outputs(root):
    records = []
    text = []
    for path in sorted(root.glob('gpu*_ouro/screen/*/*/requests.json')):
        arm = path.parents[1].name
        for row in json.loads(path.read_text()):
            records.append(dict(arm=arm, source=str(path), **row))
            text.append(f"ARM: {arm} | ROUND: {row['round']} | PROMPT: {row['prompt_id']}\n"
                        f"FINISH: {row['finish_reason']} | TOKENS: {len(row['output_ids'])}\n"
                        f"MODEL OUTPUT:\n{row['text']}\n")
    (root/'model_outputs.txt').write_text('\n'.join(text))
    (root/'model_outputs.json').write_text(json.dumps(records, ensure_ascii=False, indent=2))
    baseline = {(r['round'],r['prompt_id']):r for r in records if r['arm']=='joint_joined'}
    diagnostic = [r for r in records if r['arm']=='joint_fixed_probe']
    matched = bool(baseline and diagnostic) and all(
        (r['round'],r['prompt_id']) in baseline and
        r['output_ids']==baseline[(r['round'],r['prompt_id'])]['output_ids'] and
        r['prompt_token_ids']==baseline[(r['round'],r['prompt_id'])]['prompt_token_ids']
        for r in diagnostic)
    (root/'probe_output_parity.json').write_text(json.dumps(dict(
        diagnostic_vs_joined_output_ids_exact=matched,
        diagnostic_requests=len(diagnostic), timing_eligible=False), indent=2))
    if not matched:
        raise RuntimeError('fixed-state diagnostic changed the joined-core output IDs')


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', '--output', dest='root', type=Path, required=True)
    args, _ = parser.parse_known_args()
    try:
        core_main(arm_builder=lambda: arms(args.root))
    finally:
        if args.root.exists():
            export_outputs(args.root)
    report = json.loads((args.root/'fixed_core_probe/fixed_state.json').read_text())
    if not report['live_state_restored_exact'] or len(report['measurements']) != 48:
        raise RuntimeError('incomplete fixed-state width comparison')


if __name__ == '__main__':
    main()
