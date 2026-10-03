"""Matched draft-quality and coverage ablation; fixed target/tree budget.

Only draft metadata/memory/admission changes. S32/K8, q1-only updates, fixed
16 nodes/depth14/gate2, ordinary causal wavefront, official chat, normal EOS.
No GPU6 or occupied GPU8 use. GPU workers are ordinary subprocesses.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import time

from benchmark_chat_exploration import REPO, SCREEN_IDS, clean_env, run_one, source_digest, write_json
from benchmark_q1_root_frontier import specs


def arms(gpu, local_feedback=False, history_match=False, history_anchor=False):
    base = specs(9)[3]
    def changed(name, **env):
        return {**base, 'name': name, 'env': {**base['env'], **env}}
    priority = {'LOOPSPEC_Q1_TREE_Q1_PRIORITY': '1'}
    backoff = {'LOOPSPEC_Q1_TREE_SUFFIX_BACKOFF': '2', 'LOOPSPEC_Q1_TREE_SUFFIX_SUPPORT': '2'}
    common = [specs(9)[0], changed('current_best')]
    if history_anchor:
        anchored = changed('anchor_q1', LOOPSPEC_Q1_TREE_HISTORY_ANCHOR='1')
        from benchmark_chat_exploration import candidate
        history = candidate('anchor_ngram_only', K=8, depth=14, warmup=32,
            history_support=1, updates='', history_only=True,
            env={**base['env'], 'LOOPSPEC_Q1_TREE_HISTORY_ANCHOR': '1'})
        return common + ([anchored, history] if gpu == 5 else [history, anchored])
    if history_match:
        rebuild = changed('rebuild_links', LOOPSPEC_Q1_TREE_REBUILD_FAILURE_LINKS='1')
        tail = changed('tail_match', LOOPSPEC_Q1_TREE_MATCH_TAIL='1')
        both = changed('rebuild_tail', LOOPSPEC_Q1_TREE_REBUILD_FAILURE_LINKS='1',
                       LOOPSPEC_Q1_TREE_MATCH_TAIL='1')
        return common + ([rebuild, tail, both] if gpu == 5 else [both, tail, rebuild])
    if local_feedback:
        token = {**priority, 'LOOPSPEC_Q1_TREE_SUFFIX_BACKOFF': '1', 'LOOPSPEC_Q1_TREE_SUFFIX_SUPPORT': '1'}
        local = {**token, 'LOOPSPEC_Q1_TREE_SUFFIX_LOCAL': '1'}
        choices = [changed('committed_token_q1', **token), changed('local_token_q1', **local)]
        if gpu == 5:
            return common + choices
        return [specs(9)[0]] + choices + [changed('local_token_coverage4', **local,
                                               LOOPSPEC_Q1_TREE_LOGIT_ONLY_MIN_PATH='4')]
    if gpu == 5:
        return common + [changed('q1_priority', **priority), changed('suffix2_only', **backoff),
                         changed('priority_suffix2', **priority, **backoff)]
    return common + [changed('priority_suffix2', **priority, **backoff),
        changed('coverage_min3', **priority, **backoff, LOOPSPEC_Q1_TREE_LOGIT_ONLY_MIN_PATH='3'),
        changed('coverage_min4', **priority, **backoff, LOOPSPEC_Q1_TREE_LOGIT_ONLY_MIN_PATH='4')]


def worker(root, gpu, local_feedback=False, history_match=False, history_anchor=False):
    reports, reference = [], None
    for spec in arms(gpu, local_feedback, history_match, history_anchor):
        status, records = run_one(root, gpu, 'raven_K8_realization', spec,
                                  'screen', 1, [2, 3, 6] if local_feedback else SCREEN_IDS, 384, reference)
        reports.append(status)
        if spec['arm'] == 'loopspec' and status['eligible']:
            reference = records
        if reference is None:
            raise RuntimeError('same-GPU control failed; no unpaired runs')
        write_json(root/f'gpu{gpu}_screen.json', reports)
    write_json(root/f'gpu{gpu}_done.json', {'ended': time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--worker', type=int, choices=(5, 9))
    parser.add_argument('--local-feedback', action='store_true')
    parser.add_argument('--history-match', action='store_true')
    parser.add_argument('--history-anchor', action='store_true')
    args = parser.parse_args()
    root = args.output.resolve()
    if args.worker is not None:
        worker(root, args.worker, args.local_feedback, args.history_match, args.history_anchor)
        return
    root.mkdir(parents=True, exist_ok=False)
    for filename in ('cases.json', 'raven_prompts.json', 'ouro_prompts.json'):
        shutil.copyfile(REPO/'results/chat_deep_exploration_gpu589_20261002'/filename, root/filename)
    write_json(root/'manifest.json', {'source_digest': source_digest(), 'gpus': [5, 9],
        'cap': 384, 'screen_ids': [2, 3, 6] if args.local_feedback else SCREEN_IDS,
        'local_feedback': args.local_feedback, 'normal_eos': True, 'q1_update_only': True,
        'history_match_ablation': args.history_match,
        'history_anchor_ablation': args.history_anchor,
        'fixed_tree_nodes': 16, 'tree_depth': 14, 'K': 8, 'S': 32,
        'gate': 2, 'same_schedule_controls': True, 'not_full_benchmark_accuracy': True})
    children = []
    for gpu in (5, 9):
        with (root/f'gpu{gpu}.log').open('w') as log:
            command = [sys.executable, str(Path(__file__).resolve()),
                       '--output', str(root), '--worker', str(gpu)]
            if args.local_feedback:
                command.append('--local-feedback')
            if args.history_match:
                command.append('--history-match')
            if args.history_anchor:
                command.append('--history-anchor')
            child = subprocess.Popen(command, cwd=REPO, env=clean_env(),
                stdout=log, stderr=subprocess.STDOUT)
        children.append((gpu, child))
        print(f'START GPU{gpu}, pid={child.pid}', flush=True)
    write_json(root/'workers_complete.json', [dict(gpu=gpu, returncode=child.wait())
                                            for gpu, child in children])


if __name__ == '__main__':
    main()
