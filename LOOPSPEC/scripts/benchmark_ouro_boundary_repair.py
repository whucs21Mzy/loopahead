"""Thinking real-boundary repair heads and own-q1 tails in ordinary batches.

Full S4/K1/q2=2, official reasoning template/normal EOS, identical 8-node
depth-six q1 tree and joined core in every fusion arm. No extra tree roots,
private TARGET_VERIFY, bonus forward, conflict parking or state snapshots.
Fresh LoopSpec shares the optimized numerical kernels. Complete output
differences are retained; drift is not a lossless speedup or selection.
"""
from collections import Counter
import json
from pathlib import Path
import sys

from benchmark_ouro_family import main as run_family, indexed, totals
from benchmark_ouro_final_critical import specs as critical_specs
from benchmark_raven_long_repair import quality
from run_raven_parity_short import first_difference


def specs(model, *, context_length=4096, mem_fraction=.55):
    choices = critical_specs(model, context_length=context_length,mem_fraction=mem_fraction)
    native = next(s for s in choices if s['name']=='loopspec_kernels')
    previous = next(s for s in choices if s['name']=='fusion_reference')
    base = dict(previous, env={**previous['env'],
        'LOOPSPEC_OURO_BOUNDARY_REPAIR':'off',
        'LOOPSPEC_OURO_BOUNDARY_REPAIR_SCOPE':'frontier',
        'LOOPSPEC_OURO_BOUNDARY_REPAIR_MIN_GAIN':'0.0125',
        'LOOPSPEC_OURO_FINAL_CRITICAL':'audit',
        'LOOPSPEC_OURO_FINAL_CRITICAL_RECORDS':'1',
        'LOOPSPEC_OURO_ROOT_REPAIR_ROWS':'0',
        'LOOPSPEC_OURO_CONFLICT_PARK':'off',
        'LOOPSPEC_OURO_Q1_STATE_REUSE':'off',
        'LOOPSPEC_RAVEN_ORDINARY_REPAIR':'off',
        'LOOPSPEC_RAVEN_ORDINARY_REPAIR_CONTINUATION':'off',
        'LOOPSPEC_RAVEN_ORDINARY_REPAIR_EARLY_SUCCESSORS':'off'})
    def variant(name, mode, **env):
        return dict(base,name=name,env={**base['env'],'LOOPSPEC_OURO_BOUNDARY_REPAIR':mode,**env})
    return [native,base,
        variant('fusion_boundary_audit','audit'),
        variant('fusion_boundary_heads','heads'),
        variant('fusion_boundary_tails','tails'),
        variant('fusion_costly_heads','heads',LOOPSPEC_OURO_BOUNDARY_REPAIR_SCOPE='costly'),
        variant('fusion_costly_tails','tails',LOOPSPEC_OURO_BOUNDARY_REPAIR_SCOPE='costly'),
        variant('fusion_costly_tails_gain05','tails',LOOPSPEC_OURO_BOUNDARY_REPAIR_SCOPE='costly',
                LOOPSPEC_OURO_BOUNDARY_REPAIR_MIN_GAIN='0.05'),
        variant('fusion_frontier_tails_gain05','tails',LOOPSPEC_OURO_BOUNDARY_REPAIR_MIN_GAIN='0.05'),
        variant('fusion_reference_repeat','off')]


def boundary_metrics(rows):
    numeric, hist = Counter(), Counter()
    for row in rows:
        for name,value in row['metrics'].items():
            if name.startswith(('ordinary_repair_','ouro_final_critical_')):
                if isinstance(value,(int,float)):
                    numeric[name] += value
                elif name=='ouro_final_critical_histogram':
                    hist.update(value)
    return dict(numeric=dict(numeric),final_histogram=dict(hist))


def finalize(root):
    root = Path(root)
    ref_path = root/'fusion_reference_outputs.json'
    if not (root/'summary.json').exists() or not ref_path.exists():
        return
    prompts = json.loads((root/'ouro_prompts.json').read_text())
    reference = indexed(json.loads(ref_path.read_text()))
    comparisons = []
    for report in json.loads((root/'summary.json').read_text()):
        rows = json.loads((root/(report['name']+'_outputs.json')).read_text())
        checks = []
        for row in rows:
            target = reference.get((row['round'],row['prompt_id']))
            difference = first_difference(target['output_ids'],row['output_ids']) if target else None
            checks.append(dict(round=row['round'],prompt_id=row['prompt_id'],
                prompt_exact=target is not None and row['prompt_token_ids']==target['prompt_token_ids'],
                ids_exact=target is not None and difference is None,
                first_difference=difference,finish_reason=row['finish_reason'],
                tokens=len(row['output_ids']),
                quality=quality(row['output_ids'],eos_ids=prompts[row['prompt_id']]['eos_token_ids'],
                                min_periodic_tokens=64)))
        # Every arm uses the SAME baseline-defined non-periodic prompt set.
        # A drifted or low-quality candidate is not silently removed from it.
        selected = [r for r in rows if r['prompt_id'] in report['screened_prompt_ids']]
        control = [reference[r['round'],r['prompt_id']] for r in selected
                   if (r['round'],r['prompt_id']) in reference]
        primary,ref = totals(selected),totals(control)
        selected_checks = [c for c in checks if c['prompt_id'] in report['screened_prompt_ids']]
        exact = bool(selected_checks) and all(c['prompt_exact'] and c['ids_exact'] for c in selected_checks)
        eligible = exact and all(c['quality']['repetition_eligible'] and
            not c['quality']['post_first_eos_tokens'] for c in selected_checks)
        comparisons.append(dict(name=report['name'],
            all_ids_exact_vs_fusion=bool(checks) and all(c['prompt_exact'] and c['ids_exact'] for c in checks),
            primary_ids_exact_vs_fusion=exact,
            primary_timing_eligible=eligible,
            screened_prompt_ids=report['screened_prompt_ids'],
            primary=primary,control=ref,
            same_prompt_fusion_speedup=primary['tok_s']/ref['tok_s']
                if primary['tok_s'] and ref['tok_s'] else None,
            strict_fusion_speedup=primary['tok_s']/ref['tok_s']
                if eligible and primary['tok_s'] and ref['tok_s'] else None,
            boundary=boundary_metrics(selected),raw_boundary=boundary_metrics(rows),
            output_comparison=checks))
    (root/'boundary_comparison.json').write_text(json.dumps(dict(
        scope='Fresh LoopSpec-defined non-periodic prompts, all trajectories retained; '
              'manual reasoning/answer review required. Candidate drift is not a lossless gain.',
        comparisons=comparisons),indent=2))


def main():
    try:
        run_family(spec_builder=specs,scope=__doc__)
    finally:
        if '--root' in sys.argv:
            finalize(Path(sys.argv[sys.argv.index('--root')+1]))


if __name__=='__main__':
    main()
