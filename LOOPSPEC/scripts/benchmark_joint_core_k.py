"""Separate K-graph overhead from tree shape/coverage; exact target IDs."""
from benchmark_joint_core_confirm import arms as previous_arms
from benchmark_joint_q1_core import summarize as previous_summary
from benchmark_q1_tail_sources import main as run_matched


def arms():
    choices = previous_arms()
    baseline = choices[0]
    old = next(s for s in choices if s['name'] == 'joint_8d6_coverage')
    # Capture the same arenas in the matched K on/off pair.
    old = {**old, 'name': 'joint_previous', 'env': {**old['env'],
        'LOOPSPEC_RAVEN_JOINT_Q1_K_CAPTURE': '1', 'LOOPSPEC_RAVEN_JOINT_Q1_K': '0'}}
    grouped = {**old, 'name': 'joint_k', 'env': {**old['env'], 'LOOPSPEC_RAVEN_JOINT_Q1_K': '1'}}
    all_k = {**grouped, 'name': 'joint_all_k', 'env': {**grouped['env'],
        'LOOPSPEC_RAVEN_ORDINARY_CORE_K': '1', 'LOOPSPEC_RAVEN_ORDINARY_K_CARRY': '1',
        'LOOPSPEC_RAVEN_ORDINARY_K_MAX_WIDTH': '16'}}
    result = [baseline, old, grouped, all_k,
        {**grouped, 'name': 'joint_k_check', 'env': {**grouped['env'], 'LOOPSPEC_RAVEN_JOINT_Q1_K_CHECK': '1'}}]
    for name, nodes, depth, reserve in (('8d8',8,8,1), ('8d4',8,4,4),
                                       ('12d8',12,8,4), ('12d4',12,4,6), ('16d10',16,10,4)):
        result.append({**all_k, 'name': 'joint_k_' + name, 'mode': f'online{nodes}',
            'nodes': nodes, 'depth': depth, 'reserve': reserve,
            'env': {**all_k['env'], 'LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS':
                    '1,4,8' if nodes == 8 else f'1,4,8,{nodes}'}})
    result += [
        {**all_k, 'name': 'joint_k_longest', 'env': {**all_k['env'], 'LOOPSPEC_Q1_TREE_SUFFIX_LONGEST': '1'}},
        {**all_k, 'name': 'joint_k_local', 'env': {**all_k['env'], 'LOOPSPEC_Q1_TREE_SUFFIX_LOCAL': '1'}},
        {**all_k, 'name': 'joint_k_warmup8', 'warmup': 8},
        {**all_k, 'name': 'joint_k_gate15', 'gate': 1.5},
        {**all_k, 'name': 'joint_k_minpath2', 'env': {**all_k['env'], 'LOOPSPEC_Q1_TREE_LOGIT_ONLY_MIN_PATH': '2'}},
    ]
    return result


def summarize(status, records, reference, *, cap):
    report = previous_summary(status, records, reference, cap=cap)
    wanted = report['spec']['env'].get('LOOPSPEC_RAVEN_JOINT_Q1_K') == '1'
    if wanted and records and report['joint_core'].get('joint_core_k_cycles', 0) == 0:
        report['eligible'] = report['timing_eligible'] = False
        report['notes'].append('Requested K graph never ran.')
    report['notes'].append('K capture saves uploads/replays, not recurrence iterations or model forwards.')
    return report


if __name__ == '__main__':
    run_matched(arm_builder=arms, family='raven_joint_k', report_builder=summarize,
                scope='K-graph and separately labeled tree coverage screens; normal EOS')
