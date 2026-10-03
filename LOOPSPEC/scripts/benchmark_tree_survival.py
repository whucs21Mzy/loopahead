"""Matched ancestry/width/staging ablations, official chat and normal EOS.

No blocks or target shortcuts. All Raven requests keep S32/K4, q1 updates,
16-node semantic budget, depth14, gate2 and the same saved prompts. Each GPU
has its own fresh LoopSpec control; source is frozen before worker launch.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from benchmark_chat_exploration import (REPO, SCREEN_IDS, candidate, clean_env,
    run_one, source_digest, write_json)


def arms(gpu):
    def arm(name, **env):
        return candidate(name, env={'LOOPSPEC_Q1_TREE_SURVIVAL_LEDGER': '1', **env})
    base = [candidate('loopspec', arm='loopspec', updates='')]
    if gpu == 8:
        return base + [candidate('tree_ledger_off'), arm('tree_ledger'),
            arm('ancestor_consistent', LOOPSPEC_Q1_TREE_ANCESTOR_GATE='q2_consistent'),
            arm('ancestor_confirmed', LOOPSPEC_Q1_TREE_ANCESTOR_GATE='q2_confirmed')]
    if gpu == 9:
        return base + [arm('tree_ledger'),
            arm('ancestor_consistent', LOOPSPEC_Q1_TREE_ANCESTOR_GATE='q2_consistent'),
            arm('ancestor_shared', LOOPSPEC_Q1_TREE_ANCESTOR_GATE='q2_consistent',
                LOOPSPEC_RAVEN_TREE_SHARED_METADATA='1'),
            arm('ancestor_bucket_shared', LOOPSPEC_Q1_TREE_ANCESTOR_GATE='q2_consistent',
                LOOPSPEC_RAVEN_TREE_SHARED_METADATA='1', LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS='4,8,16')]
    if gpu == 5:
        return base + [arm('tree_ledger', LOOPSPEC_Q1_TREE_SURVIVAL_RECORDS='1'),
            arm('bucket_only', LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS='4,8,16'),
            arm('shared_only', LOOPSPEC_RAVEN_TREE_SHARED_METADATA='1'),
            arm('bucket_shared', LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS='4,8,16',
                LOOPSPEC_RAVEN_TREE_SHARED_METADATA='1')]
    raise ValueError('only authorized GPUs 5,8,9')


def worker(root, gpu):
    reports, reference = [], None
    for spec in arms(gpu):
        status, records = run_one(root, gpu, 'survival', spec, 'screen', 1, SCREEN_IDS, 384, reference)
        reports.append(status)
        if spec['arm'] == 'loopspec' and status['eligible']:
            reference = records
        if reference is None:
            raise RuntimeError('fresh LoopSpec control failed; no unpaired candidates')
        write_json(root/f'gpu{gpu}_survival/screen.json', reports)
    write_json(root/f'gpu{gpu}_survival/done.json', {'ended': time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker', type=int, choices=(5, 8, 9))
    args = parser.parse_args()
    root = args.output.resolve()
    if args.worker is not None:
        worker(root, args.worker)
        return
    root.mkdir(parents=True, exist_ok=False)
    previous = REPO/'results/chat_prefix_deeper_gpu589_20261002'
    for filename in ('cases.json', 'raven_prompts.json'):
        shutil.copyfile(previous/filename, root/filename)
    write_json(root/'manifest.json', {'source_digest': source_digest(), 'cap': 384,
        'normal_eos': True, 'screen_prompt_ids': SCREEN_IDS, 'gpus': [5, 8, 9],
        'source_prompts': str(previous), 'not_full_benchmark_accuracy': True})
    children = []
    for gpu in (5, 8, 9):
        with (root/f'gpu{gpu}.log').open('w') as log:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                '--output', str(root), '--worker', str(gpu)], cwd=REPO,
                env=clean_env(), stdout=log, stderr=subprocess.STDOUT)
        children.append((gpu, child))
        print(f'START GPU{gpu} worker pid={child.pid}', flush=True)
    write_json(root/'workers_complete.json', [dict(gpu=gpu, returncode=child.wait()) for gpu, child in children])


if __name__ == '__main__':
    main()
