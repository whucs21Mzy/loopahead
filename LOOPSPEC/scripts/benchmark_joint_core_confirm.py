"""Held-broader prompt check with the same proposal policy, merge on/off."""
from benchmark_joint_core_budget import arms as budget_arms
from benchmark_joint_q1_core import summarize
from benchmark_q1_tail_sources import main as run_matched


def arms():
    choices = budget_arms()
    baseline = choices[0]
    best = next(spec for spec in choices if spec['name'] == 'joint_8d6_coverage')
    return [baseline,
        {**best, 'name': 'tree_8d6_coverage', 'env': {**best['env'],
            'LOOPSPEC_RAVEN_JOINT_Q1_CORE': 'off'}},
        best,
        {**best, 'name': 'joint_8d6_check', 'env': {**best['env'],
            'LOOPSPEC_RAVEN_JOINT_Q1_CHECK': '1'}},
    ]


if __name__ == '__main__':
    run_matched(arm_builder=arms, family='raven_joint_confirm_K8', report_builder=summarize,
                scope='8 prompts repeated; identical proposal policy with core merging off/on')
