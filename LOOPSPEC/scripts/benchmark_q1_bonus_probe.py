"""Real bonus-input q1 singleton computation, separately costed A/B."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import time
from benchmark_chat_exploration import REPO, clean_env, run_one, source_digest, write_json
from benchmark_q1_root_frontier import specs


def worker(root, gpu):
    base = specs(9)[3]
    capture = {'LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS': '1,16'}
    probe = {'LOOPSPEC_Q1_TREE_BONUS_PROBE': '1', 'LOOPSPEC_Q1_TREE_FUTURE_LOGITS': 'accepted'}
    choices = [specs(9)[0], {**base, 'name': 'capture1_control', 'env': {**base['env'], **capture}},
        {**base, 'name': 'bonus_probe_min2', 'env': {**base['env'], **capture, **probe}}]
    reports, reference = [], None
    for spec in choices:
        status, records = run_one(root, gpu, 'raven_K8_bonus', spec, 'screen',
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
    args = parser.parse_args()
    root = args.output.resolve()
    if args.worker is not None:
        worker(root, args.worker)
        return
    root.mkdir(parents=True, exist_ok=False)
    for filename in ('cases.json', 'raven_prompts.json', 'ouro_prompts.json'):
        shutil.copyfile(REPO/'results/chat_deep_exploration_gpu589_20261002'/filename, root/filename)
    write_json(root/'manifest.json', {'source_digest': source_digest(), 'gpus': [5, 9],
        'cap': 384, 'screen_ids': [2, 3, 6], 'normal_eos': True, 'q1_update_only': True,
        'additional_q1_singleton_forward': True, 'bonus_min_accept': 2,
        'main_tree_nodes': 16, 'tree_depth': 14, 'K': 8, 'S': 32, 'gate': 2,
        'same_capture_controls': True, 'not_full_benchmark_accuracy': True})
    children = []
    for gpu in (5, 9):
        with (root/f'gpu{gpu}.log').open('w') as log:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                '--output', str(root), '--worker', str(gpu)], cwd=REPO, env=clean_env(),
                stdout=log, stderr=subprocess.STDOUT)
        children.append((gpu, child))
        print(f'START GPU{gpu}, pid={child.pid}', flush=True)
    write_json(root/'workers_complete.json', [dict(gpu=gpu, returncode=child.wait()) for gpu, child in children])

if __name__ == '__main__':
    main()
