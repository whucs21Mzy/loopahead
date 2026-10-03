"""Confirm root selection after committed-ancestor fix; never use occupied GPU8.

GPU5: Ouro ancestry regression first, then Raven K4 same-GPU controls.
GPU9: independent two-round, eight-prompt Raven K8 update ablation.
All runs keep official chat templates, EOS, target/KV correctness gates.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import time

from benchmark_chat_exploration import REPO, SCREEN_IDS, clean_env, run_one, source_digest, write_json
from benchmark_q1_root_frontier import specs


def worker(root, gpu, regression_only=False):
    reports = []
    if regression_only:
        groups = [('ouro' if gpu == 5 else 'raven_root_K8', 'bonus_ancestry_regression',
                   [specs(5)[i] for i in (0, 3, 4)] if gpu == 5 else [specs(9)[i] for i in (0, 3)],
                   1, [2, 3], 192)]
    elif gpu == 5:
        # These two EOS examples exercise block reparenting without a long run.
        groups = [('ouro', 'ancestry_regression', [specs(5)[i] for i in (0, 2, 3, 4)],
                   1, [2, 3], 192),
                  ('raven_root_K4', 'screen', [specs(8)[i] for i in (0, 1, 3)],
                   1, SCREEN_IDS, 384)]
    else:
        groups = [('raven_root_K8', 'confirmation', [specs(9)[i] for i in (0, 3, 5)],
                   2, None, 384)]
    for family, phase, arms, rounds, ids, cap in groups:
        reference = None
        for spec in arms:
            status, records = run_one(root, gpu, family, spec, phase, rounds, ids, cap, reference)
            reports.append(status)
            if spec['arm'] == 'loopspec' and status['eligible']:
                reference = records
            if reference is None:
                raise RuntimeError('same-GPU target failed; no unpaired candidates')
            write_json(root/f'gpu{gpu}_{family}/{phase}.json', reports)
    write_json(root/f'gpu{gpu}_done.json', {'ended': time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker', type=int, choices=(5, 9))
    parser.add_argument('--regression-only', action='store_true')
    args = parser.parse_args()
    root = args.output.resolve()
    if args.worker is not None:
        worker(root, args.worker, args.regression_only)
        return
    root.mkdir(parents=True, exist_ok=False)
    previous = REPO/'results/chat_deep_exploration_gpu589_20261002'
    for filename in ('cases.json', 'raven_prompts.json', 'ouro_prompts.json'):
        shutil.copyfile(previous/filename, root/filename)
    write_json(root/'manifest.json', {'source_digest': source_digest(), 'gpus': [5, 9],
        'normal_eos': True, 'q1_update_only': True, 'committed_ancestor_fix': True,
        'unresolved_bonus_admission_fix': True, 'regression_only': args.regression_only,
        'same_schedule_controls': True, 'confirmation_rounds': 2,
        'not_full_benchmark_accuracy': True})
    children = []
    for gpu in (5, 9):
        with (root/f'gpu{gpu}.log').open('w') as log:
            command = [sys.executable, str(Path(__file__).resolve()),
                       '--output', str(root), '--worker', str(gpu)]
            if args.regression_only:
                command.append('--regression-only')
            child = subprocess.Popen(command, cwd=REPO, env=clean_env(),
                stdout=log, stderr=subprocess.STDOUT)
        children.append((gpu, child))
        print(f'START GPU{gpu}, worker pid={child.pid}', flush=True)
    write_json(root/'workers_complete.json', [dict(gpu=gpu, returncode=child.wait())
                                            for gpu, child in children])


if __name__ == '__main__':
    main()
