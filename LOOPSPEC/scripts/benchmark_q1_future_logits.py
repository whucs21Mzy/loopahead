"""Exact future q1 readout ablation, official chat, normal EOS, fixed graphs."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import time

from benchmark_chat_exploration import REPO, SCREEN_IDS, clean_env, run_one, source_digest, write_json
from benchmark_q1_root_frontier import specs


def arms(gpu):
    base = specs(9)[3]
    def changed(name, **env):
        return {**base, 'name': name, 'env': {**base['env'], **env}}
    common = [specs(9)[0], changed('current_best')]
    accepted = changed('future_accepted', LOOPSPEC_Q1_TREE_FUTURE_LOGITS='accepted')
    all_rows = changed('future_all', LOOPSPEC_Q1_TREE_FUTURE_LOGITS='all')
    admitted = changed('future_all_admit3', LOOPSPEC_Q1_TREE_FUTURE_LOGITS='all',
                       LOOPSPEC_Q1_TREE_FUTURE_MIN_PATH='3')
    return common + ([accepted, all_rows, admitted] if gpu == 5 else [admitted, all_rows, accepted])


def worker(root, gpu):
    reports, reference = [], None
    for spec in arms(gpu):
        status, records = run_one(root, gpu, 'raven_K8_future', spec,
            'screen', 1, SCREEN_IDS, 384, reference)
        reports.append(status)
        if spec['arm'] == 'loopspec' and status['eligible']:
            reference = records
        if reference is None:
            raise RuntimeError('same-GPU control failed')
        write_json(root/f'gpu{gpu}_screen.json', reports)
    write_json(root/f'gpu{gpu}_done.json', {'ended': time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--worker', type=int, choices=(5, 9))
    args = parser.parse_args()
    root = args.output.resolve()
    if args.worker is not None:
        worker(root, args.worker)
        return
    root.mkdir(parents=True, exist_ok=False)
    for filename in ('cases.json', 'raven_prompts.json', 'ouro_prompts.json'):
        shutil.copyfile(REPO/'results/chat_deep_exploration_gpu589_20261002'/filename, root/filename)
    write_json(root/'manifest.json', {'source_digest': source_digest(), 'gpus': [5, 9],
        'cap': 384, 'screen_ids': SCREEN_IDS, 'normal_eos': True, 'q1_update_only': True,
        'future_readouts_ablation': True, 'fixed_tree_nodes': 16, 'tree_depth': 14,
        'K': 8, 'S': 32, 'gate': 2, 'same_schedule_controls': True,
        'not_full_benchmark_accuracy': True})
    children = []
    for gpu in (5, 9):
        with (root/f'gpu{gpu}.log').open('w') as log:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                '--output', str(root), '--worker', str(gpu)], cwd=REPO, env=clean_env(),
                stdout=log, stderr=subprocess.STDOUT)
        children.append((gpu, child))
        print(f'START GPU{gpu}, pid={child.pid}', flush=True)
    write_json(root/'workers_complete.json', [dict(gpu=gpu, returncode=child.wait())
        for gpu, child in children])


if __name__ == '__main__':
    main()
