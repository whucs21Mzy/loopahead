"""Thinking core-row/operator controls; full S4, official template, normal EOS.

Norm fusion keeps native reduction/cast semantics. Tight graph captures keep
the entire eight-node draft budget and only omit dummy rows; learned pruning
is a separate proposal-policy ablation. Fresh matched LoopSpec is mandatory.
Retain every output ID, thought and answer, and compare with fusion_reference
as well as LoopSpec. Fixed-state diagnostic timings are never decode results.
"""
import argparse
import json
from pathlib import Path
import sys

from benchmark_ouro_family import main as run_family, indexed, totals
from benchmark_ouro_thinking import specs as thinking_specs
from run_raven_parity_short import first_difference


def specs(model, *, context_length=4096, mem_fraction=.55, diagnostic=None, kernel_diagnostic=None):
    choices = thinking_specs(model, context_length=context_length, mem_fraction=mem_fraction)
    previous = next(s for s in choices if s['name'] == 'fusion_previous')
    loopspec = next(s for s in choices if s['name'] == 'loopspec_kernels')
    base = dict(previous, name='fusion_reference', env={**previous['env'],
        'LOOPSPEC_OURO_NORM_FUSION': 'off', 'LOOPSPEC_Q1_TREE_ROW_PRUNING': 'off'})
    def variant(name, **env):
        return dict(base, name=name, env={**base['env'], **env})
    if diagnostic is not None:
        return [next(s for s in choices if s['name'] == 'loopspec_kernels'),
            variant('fusion_norm_diagnostic',
                LOOPSPEC_OURO_NORM_CORE_PROBE_DIR=str(Path(diagnostic).resolve()),
                LOOPSPEC_OURO_NORM_CORE_PROBE_WIDTHS='3')]
    if kernel_diagnostic is not None:
        return [next(s for s in choices if s['name'] == 'loopspec_kernels'),
            variant('fusion_kernel_diagnostic',
                LOOPSPEC_OURO_THINKING_KERNEL_PROBE_DIR=str(Path(kernel_diagnostic).resolve()),
                LOOPSPEC_OURO_THINKING_KERNEL_PROBE_WIDTHS='3')]
    pruning = dict(LOOPSPEC_Q1_TREE_ROW_PRUNING='prune',
        LOOPSPEC_Q1_TREE_ROW_PRUNING_POLICY='role',
        LOOPSPEC_Q1_TREE_ROW_PRUNING_OBSERVATIONS='3',
        LOOPSPEC_Q1_TREE_ROW_PRUNING_WINDOW='6',
        LOOPSPEC_Q1_TREE_ROW_PRUNING_PROBE='4')
    tight = dict(LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS='1,2,3,4,5,6,7,8')
    narrow = dict(LOOPSPEC_OURO_PROJECTION_MIN_ROWS='1',
                  LOOPSPEC_OURO_PROJECTION_MAX_ROWS='16')
    return [loopspec, dict(loopspec, name='loopspec_norm', env={**loopspec['env'],
            'LOOPSPEC_OURO_NORM_FUSION':'both'}), base,
        variant('fusion_norm_post', LOOPSPEC_OURO_NORM_FUSION='post'),
        variant('fusion_norm_both', LOOPSPEC_OURO_NORM_FUSION='both'),
        variant('fusion_tight', **tight), variant('fusion_prune', **pruning),
        variant('fusion_norm_tight', LOOPSPEC_OURO_NORM_FUSION='both', **tight),
        variant('fusion_norm_prune', LOOPSPEC_OURO_NORM_FUSION='both', **pruning),
        variant('fusion_qkv_narrow', LOOPSPEC_OURO_PROJECTION_KERNEL='qkv', **narrow),
        variant('fusion_qkv64_narrow', LOOPSPEC_OURO_PROJECTION_KERNEL='qkv',
                LOOPSPEC_OURO_PROJECTION_BLOCK_COLS='64', **narrow),
        variant('fusion_balanced_narrow', LOOPSPEC_OURO_PROJECTION_KERNEL='balanced', **narrow),
        variant('fusion_balanced64_narrow', LOOPSPEC_OURO_PROJECTION_KERNEL='balanced',
                LOOPSPEC_OURO_PROJECTION_BLOCK_COLS='64', **narrow),
        variant('fusion_norm_qkv_narrow', LOOPSPEC_OURO_NORM_FUSION='both',
                LOOPSPEC_OURO_PROJECTION_KERNEL='qkv', **narrow),
        variant('fusion_norm_balanced_narrow', LOOPSPEC_OURO_NORM_FUSION='both',
                LOOPSPEC_OURO_PROJECTION_KERNEL='balanced', **narrow),
        variant('fusion_q1_store', LOOPSPEC_OURO_Q1_STATE_REUSE='store',
                LOOPSPEC_OURO_Q1_STATE_CAPACITY='32'),
        variant('fusion_q1_reuse', LOOPSPEC_OURO_Q1_STATE_REUSE='reuse',
                LOOPSPEC_OURO_Q1_STATE_CAPACITY='32'),
        variant('fusion_norm_qkv64_narrow', LOOPSPEC_OURO_NORM_FUSION='both',
                LOOPSPEC_OURO_PROJECTION_KERNEL='qkv',
                LOOPSPEC_OURO_PROJECTION_BLOCK_COLS='64', **narrow),
        variant('fusion_norm_qkv64_reuse', LOOPSPEC_OURO_NORM_FUSION='both',
                LOOPSPEC_OURO_PROJECTION_KERNEL='qkv',
                LOOPSPEC_OURO_PROJECTION_BLOCK_COLS='64',
                LOOPSPEC_OURO_Q1_STATE_REUSE='reuse',
                LOOPSPEC_OURO_Q1_STATE_CAPACITY='32', **narrow)]


def finalize(root, *, diagnostic=False):
    reports = json.loads((root / 'summary.json').read_text())
    reference_path = root / 'fusion_reference_outputs.json'
    reference = indexed(json.loads(reference_path.read_text())) if reference_path.exists() else {}
    comparisons = []
    for report in reports:
        if diagnostic and report['arm'] == 'fusion':
            report.update(diagnostic_only=True, timing_eligible=False,
                same_prompt_speedup=None, strict_speedup=None)
            for field in ('raw', 'primary', 'strict_matched', 'strict_reference'):
                report[field]['tok_s'] = None
        rows = json.loads((root / (report['name'] + '_outputs.json')).read_text())
        gold, actual = [], []
        differences = []
        for row in rows:
            target = reference.get((row['round'], row['prompt_id']))
            different = first_difference(target['output_ids'], row['output_ids']) if target else None
            same = target is not None and row['prompt_token_ids'] == target['prompt_token_ids'] and different is None
            differences.append(dict(round=row['round'], prompt_id=row['prompt_id'],
                ids_exact=same, first_difference=different,
                tokens=len(row['output_ids']), finish_reason=row['finish_reason']))
            if same:
                actual.append(row)
                gold.append(target)
        optimized, baseline = totals(actual), totals(gold)
        metric_keys = set().union(*(r['metrics'] for r in rows))
        comparisons.append(dict(name=report['name'], diagnostic_only=diagnostic and report['arm'] == 'fusion',
            all_ids_exact_vs_fusion=bool(rows and reference) and all(d['ids_exact'] for d in differences),
            matched_requests=len(actual), requests=len(rows),
            strict_fusion_speedup=optimized['tok_s'] / baseline['tok_s']
                if not diagnostic and optimized['tok_s'] and baseline['tok_s'] else None,
            primary=report['primary'], output_comparison=differences,
            pruning={k:sum(r['metrics'].get(k, 0) for r in rows)
                for k in metric_keys if k.startswith('q1_tree_row_pruning_')},
            state_reuse={k:sum(r['metrics'].get(k, 0) for r in rows)
                for k in metric_keys if k.startswith('q1_state_reuse_')}))
    (root / 'summary.json').write_text(json.dumps(reports, indent=2))
    (root / 'core_comparison.json').write_text(json.dumps(comparisons, indent=2))
    if diagnostic:
        (root / 'selection.json').write_text(json.dumps(dict(selected_spec=None,
            fastest_screened_candidate=None, scope='Diagnostic replay is not eligible for throughput selection.'), indent=2))


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--diagnostic', action='store_true')
    parser.add_argument('--kernel-diagnostic', action='store_true')
    local, _ = parser.parse_known_args()
    if local.diagnostic and local.kernel_diagnostic:
        parser.error('run norm and projection diagnostics separately')
    if local.diagnostic:
        sys.argv.remove('--diagnostic')
    if local.kernel_diagnostic:
        sys.argv.remove('--kernel-diagnostic')
    builder = lambda model, **kwargs: specs(model, **kwargs,
        diagnostic=local.root / 'norm_probe' if local.diagnostic else None,
        kernel_diagnostic=local.root / 'kernel_probe' if local.kernel_diagnostic else None)
    try:
        run_family(spec_builder=builder, scope=__doc__)
    finally:
        if (local.root / 'summary.json').exists():
            finalize(local.root, diagnostic=local.diagnostic or local.kernel_diagnostic)


if __name__ == '__main__':
    main()
