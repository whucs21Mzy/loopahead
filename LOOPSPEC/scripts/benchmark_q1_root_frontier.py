"""Root placement, q1 depth, and multi-token commit mechanisms, normal EOS.

q1 alone updates the automaton in all update-enabled arms. q2 may still be an
ordinary LoopSpec endpoint/root hint; it never replaces q1 tree verification.
Each schedule has a same-GPU LoopSpec target; mechanism arms have own controls.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import time

from benchmark_chat_exploration import (REPO, SCREEN_IDS, candidate, clean_env,
    run_one, source_digest, write_json)


def specs(gpu):
    K = 1 if gpu == 5 else 4 if gpu == 8 else 8
    common = {'LOOPSPEC_Q1_TREE_SURVIVAL_LEDGER': '1',
              'LOOPSPEC_RAVEN_TREE_SHARED_METADATA': '1'}
    if gpu != 5:
        common['LOOPSPEC_Q1_TREE_ANCESTOR_GATE'] = 'q2_consistent'
    def arm(name, policy='birth', **kwargs):
        return candidate(name, K=K, depth=6 if gpu == 5 else 14,
            warmup=0 if gpu == 5 else 32, history_support=1,
            env={**common, 'LOOPSPEC_Q1_TREE_ROOT_POLICY': policy, **kwargs.pop('env', {})}, **kwargs)
    baseline = candidate('loopspec', arm='loopspec', K=K, updates='')
    if gpu == 5:
        return [baseline, arm('q1_tree_no_private_block'),
            arm('q1_private_block_birth', mode='online16commit', block_min=3),
            arm('q1_private_block_frontier', 'q1_frontier', mode='online16commit', block_min=3),
            arm('q1_private_block_reliable', 'reliable', mode='online16commit', block_min=3),
            arm('q1_private_block_history_only', mode='online16commit', block_min=3,
                updates='', history_only=True)]
    return [baseline, arm('q1_birth_gated'), arm('q1_only_frontier', 'q1_frontier'),
        arm('q1_reliable_frontier', 'reliable'), arm('q1_committed_root', 'committed'),
        arm('reliable_ngram_only', 'reliable', updates='', history_only=True)]


def worker(root, gpu):
    family = 'ouro' if gpu == 5 else 'raven_root_K4' if gpu == 8 else 'raven_root_K8'
    reports, reference = [], None
    for spec in specs(gpu):
        status, records = run_one(root, gpu, family, spec, 'screen', 1, SCREEN_IDS, 384, reference)
        reports.append(status)
        if spec['arm'] == 'loopspec' and status['eligible']:
            reference = records
        if reference is None:
            raise RuntimeError('same-GPU target failed; do not run unpaired candidates')
        write_json(root/f'gpu{gpu}_{family}/screen.json', reports)
    if gpu != 5:
        # Bounded private-block mechanism test, not disabling correctness gates.
        # These two normal-EOS examples fit cap192 and have a fresh short control.
        reference = None
        K = 4 if gpu == 8 else 8
        mechanism = [candidate('short_loopspec', arm='loopspec', K=K, updates=''),
            candidate('forced_private_block', K=K, mode='online16commit', depth=14,
                block_min=3, mechanism=True, env={
                    'LOOPSPEC_Q1_TREE_SURVIVAL_LEDGER': '1',
                    'LOOPSPEC_Q1_TREE_ROOT_POLICY': 'reliable',
                    'LOOPSPEC_Q1_TREE_ANCESTOR_GATE': 'q2_consistent',
                    'LOOPSPEC_RAVEN_TREE_SHARED_METADATA': '1',
                    'LOOPSPEC_RAVEN_BLOCK_CACHE_ONLY': '0',
                    'LOOPSPEC_RAVEN_Q1_BLOCK_NET_CYCLE_GATE': '0',
                    'LOOPSPEC_RAVEN_BLOCK_BULK_KV': '1',
                    'LOOPSPEC_RAVEN_Q1_BLOCK_LATE_TAKEOVER': '1',
                    'LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_MAX_LANES': '2'})]
        for spec in mechanism:
            status, records = run_one(root, gpu, family, spec, 'block_mechanism', 1, [2, 3], 192, reference)
            reports.append(status)
            if spec['arm'] == 'loopspec' and status['eligible']:
                reference = records
            if reference is None:
                raise RuntimeError('short target failed')
            write_json(root/f'gpu{gpu}_{family}/screen.json', reports)
    write_json(root/f'gpu{gpu}_{family}/done.json', {'ended': time.time()})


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
    previous = REPO/'results/chat_deep_exploration_gpu589_20261002'
    for filename in ('cases.json', 'raven_prompts.json', 'ouro_prompts.json'):
        shutil.copyfile(previous/filename, root/filename)
    write_json(root/'manifest.json', {'source_digest': source_digest(), 'cap': 384,
        'normal_eos': True, 'gpus': [5, 8, 9], 'screen_ids': SCREEN_IDS,
        'same_schedule_controls': True, 'q1_update_only': True,
        'not_full_benchmark_accuracy': True, 'private_block_mechanism_cap': 192})
    children = []
    for gpu in (5, 8, 9):
        with (root/f'gpu{gpu}.log').open('w') as log:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                '--output', str(root), '--worker', str(gpu)], cwd=REPO, env=clean_env(),
                stdout=log, stderr=subprocess.STDOUT)
        children.append((gpu, child))
        print(f'START GPU{gpu}, worker pid={child.pid}', flush=True)
    write_json(root/'workers_complete.json', [dict(gpu=gpu, returncode=child.wait()) for gpu, child in children])


if __name__ == '__main__':
    main()
