"""Fresh normal-EOS controls and real operand kernel diagnostics (not TPS)."""
import argparse
import json
from pathlib import Path

from benchmark_ouro_joint_core import arms as core_arms, main as core_main


def arms(root):
    choices = {x['name']: x for x in core_arms()}
    base = choices['joint_joined']
    return [choices['loopspec'], base, {**base, 'name': 'joint_projection_probe',
        'env': {**base['env'], 'LOOPSPEC_OURO_PROJECTION_PROBE_DIR':
            str(root.resolve()/'projection_probe')}}]


def export_outputs(root, *, require_parity=True, diagnostic_arm='joint_projection_probe'):
    rows, texts = [], []
    for path in sorted(root.glob('gpu*_ouro/screen/*/*/requests.json')):
        for row in json.loads(path.read_text()):
            rows.append(dict(arm=path.parents[1].name, **row))
            texts.append(f"ARM: {path.parents[1].name} | PROMPT: {row['prompt_id']} | "
                f"TOKENS: {len(row['output_ids'])} | FINISH: {row['finish_reason']}\n{row['text']}\n")
    (root/'model_outputs.txt').write_text('\n'.join(texts))
    (root/'model_outputs.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    baseline = {(r['round'], r['prompt_id']): r for r in rows if r['arm']=='joint_joined'}
    diag = [r for r in rows if r['arm']==diagnostic_arm]
    parity = bool(baseline and diag) and all((r['round'],r['prompt_id']) in baseline and
        r['output_ids']==baseline[(r['round'],r['prompt_id'])]['output_ids'] and
        r['prompt_token_ids']==baseline[(r['round'],r['prompt_id'])]['prompt_token_ids'] for r in diag)
    (root/'probe_output_parity.json').write_text(json.dumps(dict(
        diagnostic_output_ids_exact=parity, requests=len(diag)), indent=2))
    if require_parity and not parity: raise RuntimeError('projection diagnostic changed joined output IDs')


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', '--output', dest='root', type=Path, required=True)
    args, _ = parser.parse_known_args()
    completed = False
    try:
        core_main(arm_builder=lambda: arms(args.root))
        completed = True
    finally:
        if args.root.exists(): export_outputs(args.root, require_parity=completed)
    report = json.loads((args.root/'projection_probe/projection_kernels.json').read_text())
    if not report['widths'] or not all(x['live_state_restored_exact'] for x in report['widths']):
        raise RuntimeError('missing or unsafe projection probe')


if __name__=='__main__': main()
