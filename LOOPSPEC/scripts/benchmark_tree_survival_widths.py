"""After owned screen workers finish, test actual semantic width separately.

Each authorized GPU has fresh LoopSpec and gated/shared fixed16 controls.
This driver does not mutate serving source or stop another process.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from benchmark_chat_exploration import (REPO, SCREEN_IDS, candidate, clean_env,
    run_one, write_json)


def worker(root, gpu):
    while not (root/f'gpu{gpu}_survival/done.json').exists():
        if (root/'workers_complete.json').exists():
            raise RuntimeError('screen worker ended without a completion marker')
        time.sleep(5)
    env = {'LOOPSPEC_Q1_TREE_SURVIVAL_LEDGER': '1',
           'LOOPSPEC_Q1_TREE_ANCESTOR_GATE': 'q2_consistent',
           'LOOPSPEC_RAVEN_TREE_SHARED_METADATA': '1'}
    variant = {5: dict(name='gated_shared4d4', mode='online4', nodes=4, depth=4, reserve=1),
               8: dict(name='gated_shared8d6', mode='online8', nodes=8, depth=6),
               9: dict(name='gated_shared16adaptive', mode='online16adaptive', nodes=16, depth=14)}[gpu]
    specs = [candidate('loopspec_width_control', arm='loopspec', updates=''),
             candidate('gated_shared16_control', env=env), candidate(env=env, **variant)]
    reports, reference = [], None
    for spec in specs:
        status, records = run_one(root, gpu, 'widths', spec, 'width_screen', 1, SCREEN_IDS, 384, reference)
        reports.append(status)
        if spec['arm'] == 'loopspec' and status['eligible']:
            reference = records
        if reference is None:
            raise RuntimeError('width control failed; no unpaired candidate')
        write_json(root/f'gpu{gpu}_widths/screen.json', reports)
    write_json(root/f'gpu{gpu}_widths/done.json', {'ended': time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--worker', type=int, choices=(5, 8, 9))
    args = parser.parse_args()
    root = args.root.resolve()
    if args.worker is not None:
        worker(root, args.worker)
        return
    children = []
    for gpu in (5, 8, 9):
        with (root/f'gpu{gpu}_widths.log').open('w') as log:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                '--root', str(root), '--worker', str(gpu)], cwd=REPO,
                env=clean_env(), stdout=log, stderr=subprocess.STDOUT)
        children.append((gpu, child))
    write_json(root/'width_workers_complete.json', [dict(gpu=gpu, returncode=child.wait()) for gpu, child in children])


if __name__ == '__main__':
    main()
