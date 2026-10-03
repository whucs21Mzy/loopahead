"""Re-screen small trees now that their core can share an ordinary batch.

The coverage variants are explicitly compound proposal-policy experiments;
they do not isolate the contributions of priority and suffix backoff.
"""
from benchmark_joint_q1_core import arms as core_arms, summarize
from benchmark_q1_tail_sources import main as run_matched


def arms():
    choices = core_arms()
    baseline = choices[0]
    base = next(spec for spec in choices if spec['name'] == 'joint_tile32')
    baseline = {**baseline, 'env': {**baseline['env'], 'LOOPSPEC_RAVEN_SMALL_GEMM_TILE': 'adaptive32'}}
    result = [baseline, base]
    for nodes, depth, reserve in ((8, 6, 2), (4, 4, 1)):
        name = f'joint_{nodes}d{depth}'
        small = {**base, 'name': name, 'mode': f'online{nodes}', 'nodes': nodes,
                 'depth': depth, 'reserve': reserve,
                 'env': {**base['env'], 'LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS':
                         '1,4,8' if nodes == 8 else '1,4'}}
        result += [small,
            {**small, 'name': name + '_coverage', 'env': {**small['env'],
                'LOOPSPEC_Q1_TREE_Q1_PRIORITY': '1',
                'LOOPSPEC_Q1_TREE_SUFFIX_BACKOFF': '1',
                'LOOPSPEC_Q1_TREE_SUFFIX_SUPPORT': '1',
                'LOOPSPEC_Q1_TREE_LOGIT_ONLY_MIN_PATH': '3'}}]
    return result


if __name__ == '__main__':
    run_matched(arm_builder=arms, family='raven_joint_budget_K8', report_builder=summarize,
                scope='shared core budget + separately labeled compound coverage policy')
