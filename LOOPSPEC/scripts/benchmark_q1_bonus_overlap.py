"""Matched bonus K-graph / overlap ablation with full outputs and causal controls."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import time
from benchmark_chat_exploration import REPO, clean_env, run_one, source_digest, write_json
from benchmark_q1_root_frontier import specs


def worker(root, gpu, batch4=False):
    base = specs(9)[3]
    capture = {'LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS': '1,16',
               'LOOPSPEC_Q1_TREE_BONUS_CAPTURE_CORE_GROUP': '1'}
    probe = {'LOOPSPEC_Q1_TREE_BONUS_PROBE': '1',
             'LOOPSPEC_Q1_TREE_FUTURE_LOGITS': 'accepted'}
    group = {'LOOPSPEC_Q1_TREE_BONUS_CORE_GROUP': '1'}
    arms = [
        {**base, 'name': 'tree_capture_control', 'env': {**base['env'], **capture}},
        {**base, 'name': 'bonus_serial', 'env': {**base['env'], **capture, **probe}},
        {**base, 'name': 'bonus_group_serial', 'env': {**base['env'], **capture, **probe, **group}},
        {**base, 'name': 'bonus_group_overlap', 'env': {**base['env'], **capture, **probe, **group,
                                                     'LOOPSPEC_Q1_TREE_BONUS_OVERLAP': '1'}},
    ]
    if batch4:
        capture.update(LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS='1,4,16',
                       LOOPSPEC_Q1_TREE_BONUS_CAPTURE_NODES='4')
        arms = [
            {**base, 'name': 'tree_capture_control', 'env': {**base['env'], **capture}},
            {**base, 'name': 'bonus_single_overlap', 'env': {**base['env'], **capture, **probe, **group,
                                                           'LOOPSPEC_Q1_TREE_BONUS_OVERLAP': '1'}},
            {**base, 'name': 'bonus_adaptive4_overlap', 'env': {**base['env'], **capture, **probe, **group,
                'LOOPSPEC_Q1_TREE_BONUS_OVERLAP': '1', 'LOOPSPEC_Q1_TREE_BONUS_NODES': '4'}},
        ]
    # Fresh same-card target reference first; reverse candidate order on card 9.
    choices = [specs(9)[0], *(arms if gpu == 5 else reversed(arms))]
    reports, reference = [], None
    for spec in choices:
        status, records = run_one(root, gpu, 'raven_K8_bonus_overlap', spec, 'screen',
            1, [2, 3, 6], 384, reference)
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
    parser.add_argument('--batch4', action='store_true')
    args = parser.parse_args()
    root = args.output.resolve()
    if args.worker is not None:
        worker(root, args.worker, args.batch4)
        return
    root.mkdir(parents=True, exist_ok=False)
    for filename in ('cases.json', 'raven_prompts.json', 'ouro_prompts.json'):
        shutil.copyfile(REPO/'results/chat_deep_exploration_gpu589_20261002'/filename, root/filename)
    archive = root/'source.tar.gz'
    subprocess.run(['tar', '-czf', str(archive), 'sglang_recurrent',
        'scripts/benchmark_q1_bonus_overlap.py', 'scripts/benchmark_chat_exploration.py',
        'scripts/benchmark_q1_root_frontier.py', 'scripts/benchmark_q1_tree_memory.py'],
        cwd=REPO, check=True)
    write_json(root/'manifest.json', {'source_digest': source_digest(),
        'source_archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
        'gpus': [5, 9], 'cap': 384, 'screen_ids': [2, 3, 6], 'normal_eos': True,
        'q1_update_only': True, 'bonus_min_accept': 2, 'main_tree_nodes': 16,
        'tree_depth': 14, 'K': 8, 'S': 32, 'gate': 2, 'same_capture_controls': True,
        'reverse_candidate_order_on_gpu9': True, 'not_full_benchmark_accuracy': True})
    write_json(root/'experiment.json', {'bonus_row_batch_cap': 4 if args.batch4 else 1,
        'no_widening_when_root_only': True, 'same_capture_controls': True})
    children = []
    for gpu in (5, 9):
        with (root/f'gpu{gpu}.log').open('w') as log:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                '--output', str(root), '--worker', str(gpu), *(['--batch4'] if args.batch4 else [])], cwd=REPO, env=clean_env(),
                stdout=log, stderr=subprocess.STDOUT)
        children.append((gpu, child))
        print(f'START GPU{gpu}, pid={child.pid}', flush=True)
    write_json(root/'workers_complete.json', [dict(gpu=gpu, returncode=child.wait()) for gpu, child in children])


if __name__ == '__main__':
    main()
