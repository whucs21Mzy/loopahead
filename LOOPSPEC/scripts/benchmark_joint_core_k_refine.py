"""Include a K-optimized LoopSpec control; q1 suffix alternatives are drafts."""
from benchmark_joint_core_k import arms as screen_arms, summarize
from benchmark_q1_tail_sources import main as run_matched


def arms():
    choices = screen_arms()
    names = {s['name']:s for s in choices}
    baseline = choices[0]
    native_k = {**baseline, 'name': 'loopspec_k', 'env': {**baseline['env'],
        'LOOPSPEC_RAVEN_ORDINARY_CORE_K':'1', 'LOOPSPEC_RAVEN_ORDINARY_K_CARRY':'1',
        'LOOPSPEC_RAVEN_ORDINARY_K_MAX_WIDTH':'16'}}
    longest = names['joint_k_longest']
    mix = {**longest, 'name':'joint_k_mix', 'env':{**longest['env'], 'LOOPSPEC_Q1_TREE_SUFFIX_MIX':'1'}}
    wide = names['joint_k_12d8']
    return [baseline, native_k, names['joint_previous'], names['joint_all_k'], longest, mix,
        {**longest,'name':'joint_k_longest_gate15','gate':1.5},
        {**longest,'name':'joint_k_longest_minpath2','env':{**longest['env'], 'LOOPSPEC_Q1_TREE_LOGIT_ONLY_MIN_PATH':'2'}},
        {**wide,'name':'joint_k_longest_12d8','env':{**wide['env'], 'LOOPSPEC_Q1_TREE_SUFFIX_LONGEST':'1'}},
    ]


if __name__ == '__main__':
    run_matched(arm_builder=arms, family='raven_joint_k_refine', report_builder=summarize,
        scope='K-optimized LoopSpec reference plus longest q1 suffix/alternative experiments; normal EOS')
