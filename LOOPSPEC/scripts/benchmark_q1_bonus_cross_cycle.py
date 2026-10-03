"""Bounded, same-card cross-cycle lifecycle ablation. Official chat + EOS."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from benchmark_chat_exploration import REPO, run_one, source_digest, write_json
from benchmark_q1_root_frontier import specs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, choices=(5, 9), default=5)
    parser.add_argument('--cap', type=int, default=192)
    parser.add_argument('--ids', default='2,3,6')
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--join-q2', action='store_true', help='Also compare ready-only and dependency-wait ordinary-batch joins.')
    parser.add_argument('--validation-reference', type=Path,
        help='Existing native requests.json, for final-code correctness validation only; no fresh timing comparison.')
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    for filename in ('cases.json', 'raven_prompts.json', 'ouro_prompts.json'):
        shutil.copyfile(REPO/'results/chat_deep_exploration_gpu589_20261002'/filename, root/filename)
    archive = root/'source.tar.gz'
    subprocess.run(['tar', '-czf', str(archive), 'sglang_recurrent',
                    'scripts/benchmark_q1_bonus_cross_cycle.py',
                    'scripts/benchmark_chat_exploration.py', 'scripts/benchmark_q1_root_frontier.py'],
                   cwd=REPO, check=True)
    write_json(root/'manifest.json', dict(source_digest=source_digest(),
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(), gpu=args.gpu,
        cap=args.cap, rounds=args.rounds, ids=args.ids, normal_eos=True,
        join_q2_ablation=args.join_q2,
        validation_reference=str(args.validation_reference) if args.validation_reference else None,
        counter_note='Cross-cycle bonus passes count as their own q1 tree calls; do not add bonus calls twice.'))
    base = specs(9)[3]
    capture = dict(LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS='1,4,16',
                   LOOPSPEC_Q1_TREE_BONUS_CAPTURE_CORE_GROUP='1',
                   LOOPSPEC_Q1_TREE_BONUS_CAPTURE_NODES='4')
    bonus = dict(LOOPSPEC_Q1_TREE_BONUS_PROBE='1', LOOPSPEC_Q1_TREE_BONUS_OVERLAP='1',
                 LOOPSPEC_Q1_TREE_BONUS_CORE_GROUP='1', LOOPSPEC_Q1_TREE_BONUS_NODES='4',
                 LOOPSPEC_Q1_TREE_FUTURE_LOGITS='accepted')
    arms = [
        {**base, 'name': 'tree_only', 'env': {**base['env'], **capture}},
        {**base, 'name': 'bonus_same_cycle', 'env': {**base['env'], **capture, **bonus}},
        {**base, 'name': 'bonus_cross_cycle', 'env': {**base['env'], **capture, **bonus,
            'LOOPSPEC_Q1_TREE_BONUS_CROSS_CYCLE': '1'}},
    ]
    if args.join_q2:
        cross = arms[-1]
        arms += [{**cross, 'name': 'bonus_join_' + policy,
                  'env': {**cross['env'], 'LOOPSPEC_Q1_TREE_BONUS_JOIN_Q2': policy}}
                 for policy in ('ready', 'wait')]
    if args.reverse:
        arms.reverse()
    reports, reference = [], None
    choices = [specs(9)[0], *arms]
    if args.validation_reference:
        reference = json.loads(args.validation_reference.read_text())
        if any(row['length'] != args.cap for row in reference):
            raise ValueError('validation reference has a different output cap')
        choices = [arm for arm in arms if arm['name'] == 'bonus_cross_cycle']
    for spec in choices:
        status, records = run_one(root, args.gpu, 'raven_bonus_cross', spec, 'screen',
            args.rounds, [int(v) for v in args.ids.split(',')], args.cap, reference)
        reports.append(status)
        write_json(root/'summary.json', reports)
        if not status['eligible']:
            raise RuntimeError(f"arm failed correctness/completion: {spec['name']}")
        if spec['arm'] == 'loopspec':
            reference = records
    write_json(root/'complete.json', {'completed': True})


if __name__ == '__main__':
    main()
