"""Same-stage core merging, fresh same-card reference, official normal EOS."""
from benchmark_q1_cache_repair import arms as repaired_arms
from benchmark_q1_tail_sources import main as run_matched, summarize as summarize_tail


def arms():
    baseline, base, *_ = repaired_arms()
    capture = {'LOOPSPEC_RAVEN_JOINT_Q1_CAPTURE': '1',
               'LOOPSPEC_RAVEN_JOINT_Q1_MAX_NORMAL': '16'}
    common = {**base['env'], **capture, 'LOOPSPEC_Q1_TREE_BONUS_PROBE': '0'}
    return [baseline,
        {**base, 'name': 'tree_only', 'env': {**common, 'LOOPSPEC_RAVEN_JOINT_Q1_CORE': 'off'}},
        {**base, 'name': 'joint_check', 'env': {**common,
            'LOOPSPEC_RAVEN_JOINT_Q1_CORE': 'joined', 'LOOPSPEC_RAVEN_JOINT_Q1_CHECK': '1'}},
        {**base, 'name': 'joint_split', 'env': {**common, 'LOOPSPEC_RAVEN_JOINT_Q1_CORE': 'split'}},
        {**base, 'name': 'joint_core', 'env': {**common, 'LOOPSPEC_RAVEN_JOINT_Q1_CORE': 'joined'}},
        {**base, 'name': 'tree_tile32', 'env': {**common,
            'LOOPSPEC_RAVEN_JOINT_Q1_CORE': 'off', 'LOOPSPEC_RAVEN_SMALL_GEMM_TILE': 'adaptive32'}},
        {**base, 'name': 'joint_tile32', 'env': {**common,
            'LOOPSPEC_RAVEN_JOINT_Q1_CORE': 'joined', 'LOOPSPEC_RAVEN_SMALL_GEMM_TILE': 'adaptive32'}},
        {**base, 'name': 'joint_check32', 'env': {**common,
            'LOOPSPEC_RAVEN_JOINT_Q1_CORE': 'joined', 'LOOPSPEC_RAVEN_SMALL_GEMM_TILE': 'adaptive32',
            'LOOPSPEC_RAVEN_JOINT_Q1_CHECK': '1'}},
    ]


def summarize(status, records, reference, *, cap):
    report = summarize_tail(status, records, reference, cap=cap)
    keys = {key for row in records for key in row['metrics'] if key.startswith('joint_core_')}
    report['joint_core'] = {key: (max if key.endswith('_error') else sum)(
        row['metrics'].get(key, 0) for row in records) for key in sorted(keys)}
    report['timing_eligible'] = report['eligible'] and 'check' not in report['name']
    if report['name'].startswith('joint_') and records:
        if report['joint_core'].get('joint_core_calls', 0) == 0:
            report['eligible'] = report['timing_eligible'] = False
            report['notes'].append('No joint computation executed; not a valid merge experiment.')
    report['notes'].append('Main q1 tree shares ordinary core steps; no new bonus, target block or skipped recurrence.')
    return report


if __name__ == '__main__':
    run_matched(arm_builder=arms, family='raven_joint_core_K8', report_builder=summarize,
                scope='same-stage ordinary + q1 tree actual core batch merge')
