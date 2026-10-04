"""Raven fixed-S pipeline-depth comparison: original, kernels, tree fusion.

Keep S=32, q2 at absolute loop 16, official chat/EOS, and the existing
eight-node/depth-six fusion. K=16 has only q1 and FINAL and is labelled
separately. Every K gets fresh same-card controls and exact output-ID checks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from benchmark_chat_exploration import REPO, repetition, write_json
from benchmark_core_wait import arms as core_arms
from benchmark_q1_continuous_coverage import summarize as coverage_summary
from benchmark_q1_tail_sources import main as run_matched
from benchmark_raven_context_witness import arms as witness_arms
sys.path.insert(0, str(REPO))
from sglang_recurrent.loopspec.pipeline import PipelineSchedule

FAMILY = 'raven_pipeline_depth'
S = 32
COUNTERS = (
    'first_accept', 'first_reject', 'second_accept', 'second_reject',
    'ordinary_core_model_batches', 'ordinary_core_fused_cycles',
    'joint_core_calls', 'joint_core_batches', 'joint_core_k_cycles',
    'joint_core_model_batches_saved', 'joint_post_calls', 'joint_post_model_batches_saved',
    'q1_tree_calls', 'q1_tree_nodes', 'q1_tree_target_rows', 'q1_tree_accepted',
    'q1_total_forward_passes', 'q1_total_target_rows', 'q1_block_calls',
    'q1_tree_continuous_covered_nonroot_positions', 'q1_tree_continuous_grouped_extra_tokens',
    'q1_tree_continuous_no_commit_cycles', 'committed_multi_token_cycles',
    'q1_tree_survival_calls', 'q1_tree_survival_root_selected',
    'q1_tree_survival_final_predictions_compared', 'q1_tree_survival_final_predictions_matched',
    'q1_tree_survival_final_nonroot_nodes', 'q1_tree_survival_final_cache_used_nodes',
    'decision_read_sync_wait_seconds', 'decision_read_cpu_after_sync_seconds',
    'q1_tree_host_wait_seconds', 'q1_tree_gpu_before_role_seconds',
    'q1_tree_gpu_overlap_seconds', 'q1_tree_gpu_after_role_seconds',
    'q1_tree_coverage_history_prepare_seconds', 'q1_tree_coverage_refill_prepare_seconds',
)


def schedule_info(first):
    PipelineSchedule(S, first)  # Validate K before division or GPU setup.
    second = 16 if first < 16 else None
    schedule = PipelineSchedule(S, first, second // first if second else None)
    return dict(total_loops=S, K=first, pipeline_levels=schedule.depth,
        q1_loop=first, q2_loop=second, final_loop=S,
        native_lane_bound=schedule.max_rows,
        fusion_lane_capacity=max(64, schedule.max_rows))


def arms(first=8, *, mem_fraction=0.60):
    info = schedule_info(first)
    old = {s['name']: s for s in witness_arms(timing_only=True)}
    original = next(s for s in core_arms() if s['name'] == 'loopspec')
    choices = (('loopspec_original', original), ('loopspec_kernels', old['loopspec_kernels']),
               ('fusion_tree8', old['tree8_control']))
    result = []
    for name, base in choices:
        env = {**base['env'], 'LOOPSPEC_Q1_TREE_ROOT_GRAFT': 'off',
            'LOOPSPEC_Q1_TREE_CONTEXT_WITNESS': 'off', 'LOOPSPEC_Q1_TREE_FRONTIER_LEDGER': '0',
            'LOOPSPEC_Q1_TREE_STRUCTURE_LEDGER': '0', 'LOOPSPEC_Q1_TREE_SURVIVAL_RECORDS': '0'}
        if first == 1:
            # A one-step schedule already uses the ordinary single-role graph.
            # The K>=2 ordinary group is unsupported and cannot save a launch
            # here. Keep generic kernels, ordinary causal rows, and the regular
            # normal/tree joint core/post graphs in their respective arms.
            env.update(LOOPSPEC_RAVEN_ORDINARY_CORE_K='0',
                LOOPSPEC_RAVEN_ORDINARY_K_CARRY='0',
                LOOPSPEC_RAVEN_JOINT_Q1_K_CAPTURE='0',
                LOOPSPEC_RAVEN_JOINT_Q1_K='0')
        if base['arm'] == 'fusion':
            # K1 has a native bound of 168: the old fixed 64 would be invalid.
            # Retain 64 for the other schedules; never shrink native capacity.
            env['LOOPSPEC_RAVEN_ORDINARY_CAUSAL_ROWS'] = str(info['fusion_lane_capacity'])
        result.append({**base, 'name': name, 'K': first, 'env': env,
            'mem_fraction_static': mem_fraction, 'q1_only': info['q2_loop'] is None,
            'schedule': info})
    return result


def speedup(report, control):
    """Failed/empty arms must not produce ratios or mask the original error."""
    if control is None or not all(r['eligible'] and r['timing_eligible']
                                 for r in (report, control)):
        return None
    rates = report['tok_s'], control['tok_s']
    if any(rate is None or rate <= 0 for rate in rates):
        return None
    return rates[0] / rates[1]


def work(records, spec):
    total = lambda name: sum(r['metrics'].get(name, 0) for r in records)
    result = {name: total(name) for name in COUNTERS}
    calls = result['q1_tree_calls']
    result.update(pipeline_cycles=total('pipeline_cycles'), recurrent_rows=total('recurrent_rows'),
        post_rows=total('post_rows'),
        actual_core_batches=result['ordinary_core_model_batches']
            + spec['K'] * result['q1_total_forward_passes'] - result['joint_core_model_batches_saved'],
        model_row_iteration_proxy=total('recurrent_rows') + spec['K'] * result['q1_total_target_rows'],
        mean_q1_accept_including_root=result['q1_tree_accepted'] / calls if calls else None,
        extra_final_per_tree=result['q1_tree_continuous_grouped_extra_tokens'] / calls if calls else None,
        joint_core_calls_per_tree=result['joint_core_calls'] / calls if calls else None)
    return result


def summarize(status, records, reference, *, cap):
    report = coverage_summary(status, records, reference, cap=cap)
    report['schedule'] = status['spec']['schedule']
    report['work'] = work(records, status['spec'])
    report['timing_eligible'] = report['eligible']
    aligned = all(r.get('request_id') and r['request_id'] == r['metrics'].get('request_id')
        and r['metrics']['decode_tokens'] == len(r['output_ids']) - 1 for r in records)
    if not aligned:
        report['eligible'] = report['timing_eligible'] = False
        report['notes'].append('Request identity or decode-token accounting failed.')
    if status['spec']['arm'] == 'fusion':
        for row in records:
            m = row['metrics']
            if (m.get('q1_total_forward_passes', 0) != m.get('q1_tree_calls', 0)
                    or m.get('q1_block_calls', 0) or m.get('q1_tree_coverage_bonus_probe_calls', 0)):
                report['eligible'] = report['timing_eligible'] = False
                report['notes'].append('Unexpected independent forward/block work.')
        # Some short requests stop before the common 32-token tree warmup.
        if any(len(r['output_ids']) > 64 for r in records) and not report['work']['q1_tree_calls']:
            report['eligible'] = report['timing_eligible'] = False
            report['notes'].append('Fusion generated long requests without executing a q1 tree.')
    report['notes'].extend([
        'S=32 is fixed. Changing K changes both pipeline depth S/K and the early q1 readout strength.',
        'q2 is fixed at absolute loop 16 for K1/2/4/8; K16 has no distinct q2 and is a separate two-endpoint boundary case.',
        'First/second acceptance counters include computed FINAL lanes, including branches later pruned; not canonical-token accuracy.',
        'Original and kernel controls both retain native LoopSpec scheduling. Generic kernels are shared by the optimized control and fusion.',
        'K1 disables only redundant/unsupported K-step graph grouping; regular ordinary and joint core/post graphs remain active.',
        'The model-row proxy mixes unpadded ordinary rows with captured tree rows, not physical padded-kernel FLOPs.',
        'Corrected Raven, position-indexed state seed 0, official chat and normal EOS; inspect full outputs and cross-K parity.',
    ])
    return report


def finalize(root):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text())
    prompts = {r['prompt_id']: r for r in json.loads((root / 'raven_prompts.json').read_text())}
    records = [dict(arm=p.parents[1].name, **r)
        for p in sorted(root.glob(f'gpu*_{FAMILY}/screen/*/*/requests.json'))
        for r in json.loads(p.read_text())]
    write_json(root / 'model_outputs.json', records)
    (root / 'model_outputs.txt').write_text('\n'.join(
        f"ARM: {r['arm']} | ROUND: {r['round']} | PROMPT: {r['prompt_id']} "
        f"({prompts[r['prompt_id']]['name']}) | TOKENS: {len(r['output_ids'])} | FINISH: {r['finish_reason']}\n{r['text']}\n"
        for r in records))
    reports = json.loads((root / 'summary.json').read_text())
    controls = {r['name']: r for r in reports}
    rows = []
    for report in reports:
        values = [r for r in records if r['arm'] == report['name']]
        suites = []
        for suite in ('arithmetic', 'mixed'):
            selected = [r for r in values if prompts[r['prompt_id']]['suite'] == suite]
            if not selected:
                continue
            tokens = sum(r['metrics']['decode_tokens'] for r in selected)
            seconds = sum(r['metrics']['decode_seconds'] for r in selected)
            suites.append(dict(suite=suite, requests=len(selected), tokens=tokens,
                seconds=seconds, tok_s=tokens / seconds, work=work(selected, report['spec'])))
        rows.append(dict(name=report['name'], schedule=report['schedule'], spec=report['spec'],
            eligible=report['eligible'], parity_exact=report['parity_exact'],
            timing_eligible=report['timing_eligible'], tok_s=report['tok_s'],
            tokens=report['totals']['decode_tokens'], seconds=report['totals']['decode_seconds'],
            work=report['work'], suites=suites,
            speedup_vs_original=speedup(report, controls.get('loopspec_original')),
            speedup_vs_kernels=speedup(report, controls.get('loopspec_kernels')),
            natural_eos_requests=report['natural_eos_requests'],
            length_limited_requests=report['length_limited_requests'],
            per_prompt=[dict(round=r['round'], prompt_id=r['prompt_id'], name=prompts[r['prompt_id']]['name'],
                suite=prompts[r['prompt_id']]['suite'], output_tokens=len(r['output_ids']),
                repeated_8gram_fraction=repetition(r['output_ids']),
                decode_seconds=r['metrics']['decode_seconds'], work=work([r], report['spec'])) for r in values]))
    write_json(root / 'pipeline_depth_summary.json', dict(arms=rows,
        strict_source_digest=manifest['strict_source_digest'], gpu=manifest['gpu'],
        prompt_manifest_sha256=manifest['prompt_manifest_sha256'],
        scope=manifest['scope'], notes=reports[-1]['notes']))


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', '--output', dest='root', type=Path, required=True)
    parser.add_argument('--first', type=int, choices=(1, 2, 4, 8, 16), required=True)
    parser.add_argument('--memory-fraction', type=float, default=0.60)
    local, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    if not 0 < local.memory_fraction < 1:
        parser.error('memory fraction must be in (0,1)')
    try:
        run_matched(['--root', str(local.root), *remaining], family=FAMILY,
            arm_builder=lambda: arms(local.first, mem_fraction=local.memory_fraction),
            report_builder=summarize, scope=__doc__)
    finally:
        if (local.root / 'summary.json').exists():
            finalize(local.root)


if __name__ == '__main__':
    main()
