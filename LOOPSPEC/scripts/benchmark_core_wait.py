"""Separate exact Raven core-kernel cost from speculative conflict parking.

Normal chat/EOS, fresh original and equally optimized LoopSpec controls.
Parking is a speculative scheduling ablation, never final authorization.
"""
from __future__ import annotations

import sys

from benchmark_joint_post import arms as post_arms, summarize as post_summary
from benchmark_q1_tail_sources import main as run_matched


RMS = 'LOOPSPEC_RAVEN_FUSED_RMS'
ADAPTER = 'LOOPSPEC_RAVEN_TWO_SOURCE_ADAPTER'
PARK = 'LOOPSPEC_RAVEN_CONFLICT_PARK'
HOLD = 'LOOPSPEC_RAVEN_CONFLICT_HOLD'


def arms():
    old = {spec['name']: spec for spec in post_arms()}
    defaults = {RMS: '0', ADAPTER: '0', PARK: 'off', HOLD: 'early',
                'LOOPSPEC_RAVEN_TWO_SOURCE_ADAPTER_CHECK': '0'}

    def variant(base, name, **env):
        return {**base, 'name': name, 'env': {**base['env'], **defaults, **env}}

    best = old['joint_post_on']
    baseline = old['loopspec']
    # Include the kernel-optimized controls in every run. Generic kernel
    # savings must not be attributed exclusively to the speculative algorithm.
    return [
        variant(baseline, 'loopspec'),
        variant(old['loopspec_k'], 'loopspec_k'),
        variant(old['loopspec_k'], 'loopspec_rms', **{RMS: '1'}),
        variant(old['loopspec_k'], 'loopspec_kernels', **{RMS: '1', ADAPTER: '1'}),
        variant(best, 'fusion_previous'),
        variant(best, 'fusion_rms', **{RMS: '1'}),
        variant(best, 'fusion_adapter', **{ADAPTER: '1'}),
        variant(best, 'fusion_kernels', **{RMS: '1', ADAPTER: '1'}),
        variant(best, 'fusion_conflict_shadow', **{PARK: 'shadow'}),
        variant(best, 'fusion_park_early', **{PARK: 'park_deep'}),
        variant(best, 'fusion_park_final', **{PARK: 'park_deep', HOLD: 'until_final'}),
        variant(best, 'fusion_kernels_park', **{RMS: '1', ADAPTER: '1', PARK: 'park_deep'}),
        variant(best, 'fusion_kernels_check', **{
            RMS: '1', ADAPTER: '1',
            'LOOPSPEC_RAVEN_TWO_SOURCE_ADAPTER_CHECK': '1',
            'LOOPSPEC_RAVEN_JOINT_Q1_K_CHECK': '1',
            'LOOPSPEC_RAVEN_JOINT_Q1_POST_CHECK': '1'}),
    ]


def summarize(status, records, reference, *, cap):
    report = post_summary(status, records, reference, cap=cap)
    keys = {key for row in records for key in row['metrics']
            if key.startswith('ordinary_conflict_')}
    report['ordinary_conflict'] = {
        key: sum(row['metrics'].get(key, 0) for row in records) for key in sorted(keys)}
    report['work'] = {key: sum(row['metrics'].get(key, 0) for row in records) for key in (
        'pipeline_cycles', 'recurrent_rows', 'post_rows', 'ordinary_core_model_batches',
        'ordinary_core_graph_launches', 'q1_tree_target_rows', 'q1_tree_calls',
        'committed_extra_tokens', 'committed_multi_token_cycles',
        'q1_tree_continuous_no_commit_cycles')}
    env = report['spec']['env']
    if env.get(PARK) == 'shadow':
        report['timing_eligible'] = False
        report['notes'].append('Shadow opportunity census does not change scheduling and is not a timing arm.')
    if env.get('LOOPSPEC_RAVEN_JOINT_Q1_K_CHECK') == '1':
        report['timing_eligible'] = False
    report['notes'].extend([
        'Fused RMS and two-source adapter preserve recurrence count; any kernel savings are also available to LoopSpec controls.',
        'A parked row-cycle is deferred work, not automatically saved work: compare total executed recurrent rows, actual core batches, cycles and final IDs.',
        'Only ordered parent FINAL can settle conflict opportunities; q2 disagreement does not authorize pruning or token submission.',
        'All arms retain the diagnostic position-indexed initial-state seed; this is not released HF accuracy evaluation.',
    ])
    return report


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    run_matched(['--cap', '384', '--ids', '2,3,6', '--arms',
                 'fusion_previous,fusion_rms,fusion_adapter,fusion_kernels', *arguments],
        arm_builder=arms, family='raven_core_wait', report_builder=summarize,
        scope='Exact core kernels and separately controlled deep-conflict parking; chat, normal EOS')


if __name__ == '__main__':
    main()
