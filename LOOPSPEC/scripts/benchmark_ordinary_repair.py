"""Four-level Raven: early q1 top-2 correction leaves in ordinary graphs.

The tree8/depth6/gate2/warmup32 configuration, q1 updates, S32/K8 and
normal EOS stay fixed. This changes speculative ordinary rows (counted),
not the tree budget or the target's final authorization. No private pass.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from benchmark_chat_exploration import write_json
from benchmark_raven_pipeline_depth import arms as depth_arms, summarize as depth_summary, finalize as depth_finalize
from benchmark_q1_tail_sources import main as run_matched

FAMILY = 'raven_pipeline_depth'
FLAG = 'LOOPSPEC_RAVEN_ORDINARY_REPAIR'


def arms():
    _, kernels, base = depth_arms(8)
    control = {**base, 'env': {**base['env'], FLAG: 'off'}}
    return [kernels, control, *[
        {**base, 'name': name, 'env': {**base['env'], FLAG: mode,
            'LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES': str(leaves)}}
        for name, mode, leaves in (('repair_shadow', 'shadow', 4),
            ('repair_top2_1', 'top2', 1), ('repair_top2_4', 'top2', 4),
            ('repair_q2_gate4', 'top2_q2_gate', 4))]]


def counters(records):
    result = Counter()
    for row in records:
        result.update({k: v for k, v in row['metrics'].items() if k.startswith('ordinary_repair_')})
    return dict(result)


def summarize(status, records, reference, *, cap):
    report = depth_summary(status, records, reference, cap=cap)
    report['repair'] = counters(records)
    if status['spec']['env'].get(FLAG) == 'shadow':
        report['timing_eligible'] = False
    for row in records:
        m = row['metrics']
        if status['spec']['env'].get(FLAG, 'off') != 'off' and 'ordinary_repair_unsettled' not in m:
            report['eligible'] = report['timing_eligible'] = False
            report['notes'].append('Repair counters missing from the service metrics; do not accept a zero-filled ledger.')
        if (m.get('ordinary_repair_unsettled', 0) or m.get('ordinary_repair_births', 0) !=
                m.get('ordinary_repair_final_used', 0) + m.get('ordinary_repair_pruned_or_unconsumed', 0)):
            report['eligible'] = report['timing_eligible'] = False
            report['notes'].append('Repair ownership/final receipt accounting did not close.')
    if status['spec']['env'].get(FLAG) in ('top2', 'top2_q2_gate') and records and not report['repair'].get('ordinary_repair_births'):
        report['eligible'] = report['timing_eligible'] = False
        report['notes'].append('The requested correction policy never created a leaf.')
    report['notes'].append('Early top-2 adds bounded ordinary leaf rows. Report real core batches AND row iterations; a cycle reduction alone is not a speedup.')
    return report


def finalize(root):
    depth_finalize(root)
    root = Path(root)
    reports = json.loads((root / 'summary.json').read_text())
    records = json.loads((root / 'model_outputs.json').read_text())
    control = next((r for r in reports if r['name'] == 'fusion_tree8'), None)
    indexed = {(r['arm'], r['round'], r['prompt_id']): r for r in records}
    rows = []
    for report in reports:
        values = [r for r in records if r['arm'] == report['name']]
        counters_complete = (report['spec']['env'].get(FLAG, 'off') == 'off'
            or (bool(values) and all('ordinary_repair_unsettled' in r['metrics'] for r in values)))
        pairs = [dict(round=r['round'], prompt_id=r['prompt_id'], same=(
            r['prompt_token_ids'] == indexed[('fusion_tree8', r['round'], r['prompt_id'])]['prompt_token_ids']
            and r['output_ids'] == indexed[('fusion_tree8', r['round'], r['prompt_id'])]['output_ids']))
            for r in values if ('fusion_tree8', r['round'], r['prompt_id']) in indexed]
        same_structure = None
        if report['name'] == 'repair_shadow':
            same_structure = all(all(r['metrics'].get(k) ==
                indexed[('fusion_tree8', r['round'], r['prompt_id'])]['metrics'].get(k)
                for k in ('pipeline_cycles', 'recurrent_rows', 'q1_tree_calls',
                          'q1_tree_nodes', 'q1_tree_accepted', 'ordinary_core_model_batches')) for r in values)
        valid = bool(counters_complete and report['eligible'] and report['timing_eligible'] and control is not None
            and control['eligible'] and control['tok_s'] and pairs and all(p['same'] for p in pairs))
        rows.append(dict(name=report['name'], tok_s=report['tok_s'], work=report['work'],
            eligible=report['eligible'] and counters_complete,
            timing_eligible=report['timing_eligible'] and counters_complete,
            counters_complete=counters_complete,
            repair=report['repair'], speedup_vs_fusion=(report['tok_s']/control['tok_s'] if valid else None),
            control_id_pairs=pairs, shadow_structure_equal=same_structure))
    write_json(root / 'ordinary_repair_summary.json', dict(arms=rows))
    if any(r['shadow_structure_equal'] is False or any(not p['same'] for p in r['control_id_pairs']) for r in rows):
        raise RuntimeError('Repair/shadow did not preserve matched output IDs or shadow structure.')


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', '--output', dest='root', type=Path, required=True)
    local, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    try:
        run_matched(['--root', str(local.root), *remaining], family=FAMILY,
            arm_builder=arms, report_builder=summarize, scope=__doc__)
    finally:
        if (local.root / 'summary.json').exists():
            finalize(local.root)


if __name__ == '__main__':
    main()
