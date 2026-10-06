"""Bounded Raven repair-prewarm ablation, without changing the main q1 tree.

Same S32/K8/q2=16, eight nodes/depth six, ordinary causal wide wavefront,
joined core/K/post and FINAL authorization in every fusion arm. Leaf-cap
and admission-gain controls change one knob each. The off package disables
only additional repair rows and their dependent sibling state cache; native
q2 alternatives and rejection recovery are unchanged. Normal EOS/raw base
completion and all output IDs are retained, including periodic baselines.
"""
from collections import Counter
import json
from pathlib import Path
import sys

from benchmark_raven_final_work import main as run_work, specs as work_specs
from benchmark_raven_long_repair import quality
from raven_best_preset import core_work
from run_raven_parity_short import first_difference


def specs(model, *, minimum=4, context_length=None, preset=None):
    kwargs = dict(minimum=minimum, context_length=context_length)
    if preset is not None:
        kwargs['preset'] = preset
    choices = work_specs(model, **kwargs)
    native = next(s for s in choices if s['name'] == 'loopspec_kernels')
    base = next(s for s in choices if s['name'] == 'fusion_off')
    if base['K'] != 8 or base['second'] != 16:
        raise ValueError('this ablation requires the current Raven-Llama/TinyLlama S32/K8/q16 profiles')
    if base['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR'] != 'top2_critical':
        raise ValueError('reference must have selective repair prewarming enabled')
    base = dict(base, name='fusion_reference')

    def variant(name, **env):
        return dict(base, name=name, env={**base['env'], **env})

    return [native, base,
        variant('fusion_repair_leaves2', LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES='2'),
        variant('fusion_repair_gain05', LOOPSPEC_RAVEN_ORDINARY_REPAIR_MIN_GAIN='0.05'),
        variant('fusion_repair_off', LOOPSPEC_RAVEN_ORDINARY_REPAIR='off',
            LOOPSPEC_RAVEN_ORDINARY_REPAIR_CONTINUATION='off',
            LOOPSPEC_RAVEN_ORDINARY_REPAIR_EARLY_SUCCESSORS='off',
            LOOPSPEC_RAVEN_Q1_SIBLING_REUSE='0'),
        variant('fusion_reference_repeat')]


def totals(rows, *, K, S):
    metrics = Counter()
    for row in rows:
        metrics.update({k:v for k,v in row['metrics'].items() if isinstance(v, (int, float))})
    tokens, seconds = metrics['decode_tokens'], metrics['decode_seconds']
    work = core_work(metrics, K=K, total_loops=S)
    calls = metrics['q1_tree_calls']
    return dict(decode_tokens=tokens, decode_seconds=seconds,
        tok_s=tokens/seconds if seconds else None,
        cycles=metrics['pipeline_cycles'], **work,
        cycles_per_token=metrics['pipeline_cycles']/tokens if tokens else None,
        core_rows_per_token=work['actual_core_row_iterations']/tokens if tokens else None,
        graph_launches=metrics['ordinary_core_graph_launches'] + metrics['joint_core_graph_launches'],
        final_nonroot_per_tree=metrics['q1_tree_survival_final_nonroot_nodes']/calls if calls else None,
        empty_cycles=metrics['q1_tree_continuous_no_commit_cycles'],
        grouped_extra_tokens=metrics['q1_tree_continuous_grouped_extra_tokens'],
        repair={k:v for k,v in metrics.items() if k.startswith(('ordinary_repair_', 'q1_sibling_cache_'))})


def finalize(root):
    root = Path(root)
    if not (root/'summary.json').exists() or not (root/'fusion_reference_outputs.json').exists():
        return
    manifest = json.loads((root/'manifest.json').read_text())
    cases = json.loads((root/'raven_prompts.json').read_text())
    reference_rows = json.loads((root/'fusion_reference_outputs.json').read_text())
    gold_path = root/'loopspec_kernels_outputs.json'
    if not gold_path.exists():
        raise ValueError('repair ablation needs fresh matched LoopSpec before fusion controls')
    baseline = json.loads(gold_path.read_text())
    baseline_checks = [dict(round=r['round'], prompt_id=r['prompt_id'],
        quality=quality(r['output_ids'], eos_ids=cases[r['prompt_id']]['eos_token_ids'],
                        min_periodic_tokens=64)) for r in baseline]
    eligible_ids = sorted({r['prompt_id'] for r in baseline if all(
        c['quality']['repetition_eligible'] for c in baseline_checks if c['prompt_id'] == r['prompt_id'])})
    reference = {(r['round'],r['prompt_id']):r for r in reference_rows}
    specs_by_name = {s['name']:s for s in manifest['specs']}
    reports = []
    for report in json.loads((root/'summary.json').read_text()):
        rows = json.loads((root/(report['name']+'_outputs.json')).read_text())
        checks = []
        for row in rows:
            target = reference.get((row['round'],row['prompt_id']))
            difference = first_difference(target['output_ids'],row['output_ids']) if target else None
            checks.append(dict(round=row['round'], prompt_id=row['prompt_id'],
                prompt_exact=target is not None and row['prompt_token_ids'] == target['prompt_token_ids'],
                ids_exact=target is not None and difference is None,
                first_difference=difference, finish_reason=row['finish_reason'],
                quality=quality(row['output_ids'],eos_ids=cases[row['prompt_id']]['eos_token_ids'],
                                min_periodic_tokens=64)))
        selected = [r for r in rows if r['prompt_id'] in eligible_ids]
        ref_selected = [reference[r['round'],r['prompt_id']] for r in selected
                        if (r['round'],r['prompt_id']) in reference]
        spec = specs_by_name[report['name']]
        primary = totals(selected,K=spec['K'],S=manifest['S'])
        control = totals(ref_selected,K=spec['K'],S=manifest['S'])
        selected_checks = [c for c in checks if c['prompt_id'] in eligible_ids]
        exact = bool(selected_checks) and all(c['prompt_exact'] and c['ids_exact'] for c in selected_checks)
        valid = exact and all(c['quality']['repetition_eligible'] for c in selected_checks)
        reports.append(dict(name=report['name'], prompt_ids=eligible_ids,
            excluded_prompt_ids=sorted({r['prompt_id'] for r in baseline}-set(eligible_ids)),
            requests=len(rows), complete_ids_exact_vs_fusion=bool(checks) and all(
                c['prompt_exact'] and c['ids_exact'] for c in checks),
            primary_ids_exact_vs_fusion=exact, primary_timing_eligible=valid,
            primary=primary, fusion_control=control,
            same_prompt_fusion_speedup=primary['tok_s']/control['tok_s']
                if primary['tok_s'] and control['tok_s'] else None,
            strict_fusion_speedup=primary['tok_s']/control['tok_s']
                if valid and primary['tok_s'] and control['tok_s'] else None,
            output_comparison=checks))
    (root/'repair_comparison.json').write_text(json.dumps(dict(
        scope='Baseline-defined periodic screen; manual content review remains required. '
              'Candidate output drift is never removed to improve its aggregate speed.',
        baseline_quality=baseline_checks, comparisons=reports),indent=2))


def main():
    try:
        run_work(spec_builder=specs,scope=__doc__)
    finally:
        if '--root' in sys.argv:
            finalize(Path(sys.argv[sys.argv.index('--root')+1]))


if __name__ == '__main__':
    main()
