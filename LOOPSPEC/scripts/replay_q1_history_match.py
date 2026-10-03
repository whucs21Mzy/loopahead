"""CPU native-automaton replay, NOT q1/model throughput or acceptance.

Use identical finalized prefix data for every matcher. Count history candidates
matching the known final sequence, root included. No speculative logits/KV,
GPU calls, model inference, or target-acceptance authorization is involved.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sglang_recurrent.loopspec.echo_tree import EchoQ1TwoTierMemory, load_echo_automaton
from sglang_recurrent.loopspec.history_anchor import AnchoredQ1HistoryMemory
from benchmark_chat_exploration import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--requests', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    automaton = load_echo_automaton()
    reports = []
    for request in json.loads(args.requests.read_text()):
        tokens = request['output_ids']
        for name, rebuild, tail in [('old', False, False), ('rebuild', True, False),
                                   ('tail', False, True), ('rebuild_tail', True, True),
                                   ('anchor', False, False)]:
            memory_type = AnchoredQ1HistoryMemory if name == 'anchor' else EchoQ1TwoTierMemory
            memory = memory_type(automaton(30000),
                request['prompt_token_ids'] + tokens[:1], 4, history_span=8)
            context = tuple(memory.committed_tokens)
            row = dict(prompt_id=request['prompt_id'], arm=name, calls=0,
                       root_only=0, candidate_nodes=0, matching_inputs=0, matching_nonroot=0)
            for index in range(len(tokens)-1):
                if index >= 31 and memory.history_support(context):
                    buffer = memory.retrieve_history(context, 14, True,
                        rebuild_links=rebuild, tail_match=tail)
                    best = 0
                    for path in buffer.candidates:
                        matches = 0
                        for expected, actual in zip(path, tokens[index:]):
                            if expected != actual:
                                break
                            matches += 1
                        best = max(best, matches)
                    row['calls'] += 1
                    row['root_only'] += all(len(path) <= 1 for path in buffer.candidates)
                    row['candidate_nodes'] += len(buffer.tree_candidates)
                    row['matching_inputs'] += best
                    row['matching_nonroot'] += max(0, best-1)
                memory.commit(context, (), tokens[index+1])
                context += (tokens[index+1],)
            reports.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {'cpu_replay_only': True,
        'not_q1_acceptance_or_model_timing': True, 'rows': reports})
    for name in ('old', 'rebuild', 'tail', 'rebuild_tail', 'anchor'):
        selected = [row for row in reports if row['arm'] == name]
        print(name, {key: sum(row[key] for row in selected) for key in
              ('calls', 'root_only', 'candidate_nodes', 'matching_inputs', 'matching_nonroot')})


if __name__ == '__main__':
    main()
