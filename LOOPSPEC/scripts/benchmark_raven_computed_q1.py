"""Reuse already-read full-prefix q1 rows; no new forward or top-k readback.

Separate ordinary endpoint publication from publishing all CPU-available
selected tree/cached/bonus rows. Keep root coverage, weak-tail policy, graph
budget, kernels, warmup, q1 updates and final authorization fixed per pair.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from benchmark_q1_tail_sources import main as run_matched
from benchmark_raven_context_repair import finalize as finalize_results
from benchmark_raven_root_coverage import arms as old_arms, summarize as old_summary


FAMILY = 'raven_computed_q1_K8'
CONTROLS = {'current_computed_available': 'current8_b4',
    'root3_context': 'current8_b4', 'root3_computed_ordinary': 'root3_context',
    'root3_computed_available': 'root3_computed_ordinary'}
MODE = 'LOOPSPEC_Q1_TREE_COMPUTED_LOGITS'


def arms(*, timing_only=False):
    old = {spec['name']: spec for spec in old_arms(timing_only=timing_only)}
    def variant(base, name, mode='off'):
        return {**base, 'name': name, 'env': {**base['env'], MODE: mode}}
    current, root = old['current8_b4'], old['root3_context']
    return [variant(old['loopspec_kernels'],'loopspec_kernels'),
        variant(current,'current8_b4'),
        variant(current,'current_computed_available','available'),
        variant(root,'root3_context'),
        variant(root,'root3_computed_ordinary','ordinary'),
        variant(root,'root3_computed_available','available')]


def summarize(status, records, reference, *, cap):
    report = old_summary(status, records, reference, cap=cap)
    totals = Counter()
    for row in records:
        totals.update({key:value for key,value in row['metrics'].items()
            if key.startswith('q1_tree_coverage_computed_')})
    report['computed_readouts'] = dict(totals)
    report['notes'].extend([
        'Computed row publication is CPU-only; it neither enables independent bonus forwards nor changes retain_future_logits/top-k tensor readback.',
        'Complete retained context, input index, absolute position and availability are checked; q1 proposals still need normal remaining-loop FINAL verification.',
        'ordinary publishes existing ordinary q1 endpoints; available additionally publishes already-read selected tree/cached/bonus inputs, never their uncomputed next input.',
        'Publication/duplicate counts are not reuse; only real lookup hits and final reuse/cycles demonstrate benefit.',
    ])
    if status['spec']['env'][MODE] != 'off' and not totals.get('q1_tree_coverage_computed_publications'):
        report['eligible'] = report['timing_eligible'] = False
        report['notes'].append('Computed q1 publisher did no work.')
    return report


def finalize(root):
    finalize_results(root, family=FAMILY, controls=CONTROLS)
    root = Path(root)
    records = json.loads((root/'model_outputs.json').read_text())
    summary = json.loads((root/'context_repair_summary.json').read_text())
    for arm in summary['arms']:
        rows = [r for r in records if r['arm'] == arm['name']]
        totals = Counter()
        for row in rows:
            totals.update({key:value for key,value in row['metrics'].items()
                if key.startswith('q1_tree_coverage_computed_')})
        arm['computed_readouts'] = dict(totals)
        arm['computed_mode'] = arm['spec']['env'][MODE]
        arm['per_prompt_computed'] = [dict(round=r['round'],prompt_id=r['prompt_id'],
            counters={k:v for k,v in r['metrics'].items() if k.startswith('q1_tree_coverage_computed_')}) for r in rows]
    (root/'computed_q1_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root','--output',dest='root',type=Path,required=True)
    parser.add_argument('--timing-only',action='store_true')
    local, remaining = parser.parse_known_args(arguments)
    try:
        run_matched(['--root',str(local.root),*remaining],
            arm_builder=lambda:arms(timing_only=local.timing_only),family=FAMILY,
            report_builder=summarize,scope=__doc__)
    finally:
        if (local.root/'summary.json').exists():
            finalize(local.root)


if __name__ == '__main__':
    main()
