"""Fixed-cost root coverage: one added candidate replaces one deep leaf.

Protect all existing depth-one/two edges. Cover uses only the old top-k;
repair adds compatible source-native q1 evidence. All remaining loops,
CUDA graphs, K8 joint core and FINAL authorization stay unchanged.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from benchmark_q1_tail_sources import main as run_matched
from benchmark_raven_context_witness import arms as old_arms, summarize as old_summary
from benchmark_raven_context_repair import finalize as finalize_results

FAMILY = 'raven_root_graft_K8'
FLAG = 'LOOPSPEC_Q1_TREE_ROOT_GRAFT'
PREFIX = 'q1_tree_coverage_root_graft_'
CONTROLS = dict(witness_shadow='tree8_control', root_cover='witness_shadow',
                root_repair='root_cover', root_novel='root_repair', witness_repair='tree8_control')


def make_heldout_manifest(root):
    """Fixed before screening: two unused GSM8K items plus two new mixed tasks."""
    from datasets import Dataset
    from transformers import AutoTokenizer
    from benchmark_chat_exploration import GSM8K, REPO, write_json

    dataset = Dataset.from_file(str(GSM8K))
    cases = []
    for index in (1, 4):
        row = dataset[index]
        cases.append(dict(name=f'heldout_gsm8k_{index}', suite='arithmetic',
            dataset_index=index,
            question=row['question'] + " Show brief reasoning, then end with 'Final answer: <number>'.",
            expected=[int(row['answer'].rsplit('####', 1)[1].strip().replace(',', ''))]))
    cases += [
        dict(name='heldout_code_chunks', suite='mixed', expected=None,
            question='Write a short Python generator that splits a list into chunks of at most n items. '
                     'Reject nonpositive n. Give one small example and briefly explain the time complexity.'),
        dict(name='heldout_cache_explanation', suite='mixed', expected=None,
            question='In about 100 words, explain why a larger cache can have a better hit rate but still '
                     'make a program slower. Include one concrete example and one way to measure the tradeoff.'),
    ]
    model = REPO / 'models/huginn-0125'
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=True)
    config = json.loads((model / 'config.json').read_text())
    generation = (json.loads((model / 'generation_config.json').read_text())
                  if (model / 'generation_config.json').exists() else config)
    eos = generation.get('eos_token_id', config['eos_token_id'])
    eos = [eos] if isinstance(eos, int) else eos
    rows = []
    for index, case in enumerate(cases):
        messages = [dict(role='system', content='You are a helpful assistant.'),
                    dict(role='user', content=case['question'])]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        rows.append(dict(**case, prompt_id=index, messages=messages, text=rendered,
            input_ids=tokenizer.encode(rendered, add_special_tokens=False),
            eos_token_ids=eos, model_eos_ids=eos, template_variant='official_exact',
            official_literal_backslash_n_count=rendered.count('\\n'),
            official_actual_newline_count=rendered.count('\n')))
    write_json(root / 'cases.json', cases)
    write_json(root / 'raven_prompts.json', rows)


def arms(*, timing_only=False):
    old = {s['name']: s for s in old_arms(timing_only=timing_only)}
    common = {FLAG: 'off', 'LOOPSPEC_Q1_TREE_ROOT_GRAFT_MIN_DEPTH': '3',
              'LOOPSPEC_Q1_TREE_FRONTIER_LEDGER': '0'}
    chosen = [{**old[name], 'env': {**old[name]['env'], **common}}
              for name in ('loopspec_kernels', 'tree8_control', 'witness_shadow')]
    base = chosen[-1]
    return [*chosen, *[{**base, 'name': 'root_' + mode,
        'env': {**base['env'], FLAG: mode}} for mode in ('cover', 'repair', 'novel')],
        {**old['witness_repair'], 'env': {**old['witness_repair']['env'], **common}}]


def counters(rows):
    result = Counter()
    for row in rows:
        result.update({k: v for k, v in row['metrics'].items()
                       if k.startswith((PREFIX, 'q1_tree_survival_root_graft_'))})
    return dict(result)


def summarize(status, records, reference, *, cap):
    report = old_summary(status, records, reference, cap=cap)
    report['root_graft'] = counters(records)
    if status['spec']['env'][FLAG] != 'off':
        for row in records:
            m = row['metrics']
            if (m.get(PREFIX + 'calls', 0) != m.get('q1_tree_calls', 0)
                    or m.get(PREFIX + 'applied', 0) != m.get('q1_tree_survival_root_graft_finished', 0)):
                report['eligible'] = report['timing_eligible'] = False
                report['notes'].append('Root-graft accounting did not settle all launched cohorts.')
    report['notes'].extend([
        'Root graft replaces at most one depth>=3 leaf, keeps all shallow edges, and never adds a target row or independent forward.',
        'Cover isolates budget reallocation using old candidates; repair additionally uses already-read q1 evidence, not future labels.',
        'Novel only admits a graft if the first missing repair candidate is absent from the baseline row; otherwise preserve the full old tree.',
        'Actual added cached FINAL inputs do not alone prove net savings: displaced deep leaves and the resulting schedule are charged.',
    ])
    return report


def finalize(root):
    root = Path(root)
    finalize_results(root, family=FAMILY, controls=CONTROLS)
    rows = json.loads((root / 'model_outputs.json').read_text())
    summary = json.loads((root / 'context_repair_summary.json').read_text())
    for arm in summary['arms']:
        values = [r for r in rows if r['arm'] == arm['name']]
        arm['root_graft'] = counters(values)
        arm['model_row_iteration_proxy'] = sum(r['metrics'].get('recurrent_rows', 0)
            + arm['spec']['K'] * r['metrics'].get('q1_total_target_rows', 0) for r in values)
        records = []
        for r in values:
            for c in r['metrics'].get('q1_tree_survival_records', []):
                g = c['evidence'].get('root_graft')
                if g is None:
                    continue
                donor_index = g['root_index'] + g['donor_depth']
                donor_reached_final = (g['removed_leaf_requested'] and c['final_nodes'] == len(c['path_tokens'])
                    and donor_index < len(r['output_ids'])
                    and r['output_ids'][donor_index-1] == g['donor_tokens'][-1])
                records.append(dict(round=r['round'], prompt_id=r['prompt_id'], **g,
                    outcome=c['outcome'], path_tokens=c['path_tokens'], final_nodes=c['final_nodes'],
                    added_cached_final=(g['added_q1_selected'] and c['final_nodes'] > 1
                        and 1 in c['cache_used_offsets']),
                    removed_donor_input_final=donor_reached_final))
        arm['graft_records'] = records
        arm['removed_donor_input_final'] = sum(r['removed_donor_input_final'] for r in records) if records else None
    summary['notes'].append('Do not confuse the static depth cap with actual post-graft paths: an at-most-one-node tradeoff can shorten one deep path while improving shallow coverage.')
    summary['notes'].append('model_row_iteration_proxy = logical unpadded ordinary recurrent rows + K * captured tree rows. This is not a physical padded-kernel FLOP/width measurement.')
    (root / 'root_graft_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', '--output', dest='root', type=Path, required=True)
    parser.add_argument('--timing-only', action='store_true')
    parser.add_argument('--heldout', action='store_true',
                        help='Use four new prompts, fixed independently of the earlier eight-prompt ledger.')
    local, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    try:
        run_matched(['--root', str(local.root), *remaining], family=FAMILY,
            arm_builder=lambda: arms(timing_only=local.timing_only), report_builder=summarize,
            manifest_builder=make_heldout_manifest if local.heldout else None,
            scope=__doc__ + (' Held-out four-prompt check.' if local.heldout else ' Eight-prompt development set.'))
    finally:
        if (local.root / 'summary.json').exists():
            finalize(local.root)


if __name__ == '__main__':
    main()
