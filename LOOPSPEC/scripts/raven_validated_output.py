"""Baseline-defined non-periodic subset; keep every raw output/ID check."""
from collections import Counter

from benchmark_raven_long_repair import quality
from raven_best_preset import core_work


def validated_output(spec, records, reference, config, cases, *, parity_exact):
    gold = reference or records
    checks = {(r['round'], r['prompt_id']): quality(r['output_ids'],
        eos_ids=cases[r['prompt_id']]['eos_token_ids'], min_periodic_tokens=64) for r in gold}
    present = {r['prompt_id'] for r in records}
    eligible_ids = [c['prompt_id'] for c in cases if c['prompt_id'] in present and all(
        checks[(r['round'], r['prompt_id'])]['repetition_eligible']
        for r in records if r['prompt_id'] == c['prompt_id'])]
    selected = [r for r in records if r['prompt_id'] in eligible_ids]
    selected_reference = [r for r in gold if r['prompt_id'] in eligible_ids]
    actual_checks = [quality(r['output_ids'],
        eos_ids=cases[r['prompt_id']]['eos_token_ids'], min_periodic_tokens=64) for r in selected]
    seconds = sum(r['metrics']['decode_seconds'] for r in selected)
    tokens = sum(r['metrics']['decode_tokens'] for r in selected)
    ref_seconds = sum(r['metrics']['decode_seconds'] for r in selected_reference)
    ref_tokens = sum(r['metrics']['decode_tokens'] for r in selected_reference)
    valid = (bool(selected) and parity_exact is not False and seconds > 0
             and ref_seconds > 0 and ref_tokens > 0
             and all(c['repetition_eligible'] for c in actual_checks))
    totals = Counter()
    for r in selected:
        totals.update({k: v for k, v in r['metrics'].items() if isinstance(v, (int, float))})
    compared, matched = totals['committed_q1_compared'], totals['committed_q1_matched']
    result = dict(eligible=valid, prompt_ids=eligible_ids,
        excluded_prompt_ids=sorted(present - set(eligible_ids)),
        tok_s=tokens/seconds if seconds else None,
        speedup_vs_matched_loopspec=((tokens/seconds)/(ref_tokens/ref_seconds)
            if valid and (reference or spec['arm'] == 'loopspec') else None),
        cycles=totals['decode_tokens'] if spec['arm'] == 'sglang' else totals['pipeline_cycles'],
        **core_work(totals, K=spec['K'], autoregressive=spec['arm'] == 'sglang',
                    total_loops=config['mean_recurrence']),
        proposal_agreement=dict(compared=compared, matched=matched,
            ratio=matched/compared if compared else None, first_reject=totals['first_reject'],
            second_accept=totals['second_accept']))
    return result, checks
