"""Isolate embedding/head graph and staging costs with unchanged core grouping.

All IO arms retain 16 nodes/depth6/gate2, official chat and normal EOS. Never
treat diagnostic timings or different output IDs as strict lossless speedups.
"""
from benchmark_ouro_joint_core import arms as core_arms, main


def arms():
    choices = {spec['name']: spec for spec in core_arms()}
    base = choices['joint_joined']
    def io(name, pre, post, check=False, packed=False, widths=None):
        return {**base, 'name': name, 'env': {**base['env'],
            'LOOPSPEC_OURO_JOINT_Q1_INLINE_PRE': str(int(pre)),
            'LOOPSPEC_OURO_JOINT_Q1_INLINE_POST': str(int(post)),
            'LOOPSPEC_OURO_JOINT_Q1_PACK_METADATA': str(int(packed)),
            'LOOPSPEC_OURO_JOINT_Q1_CHECK': str(int(check)),
            **({'LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS': widths} if widths else {})}}
    return [choices['loopspec'], io('joint_joined', False, False),
            io('joint_inline_pre', True, False), io('joint_inline_post', False, True),
            io('joint_inline_both', True, True), io('joint_inline_check', True, True, True),
            io('joint_packed', False, False, packed=True),
            io('joint_inline_packed', True, True, packed=True),
            io('joint_packed_check', True, True, check=True, packed=True),
            # Fixed candidate budget: only trim physically padded graph rows.
            io('joint_compact_graphs', False, False, widths='4,8,12,16')]


if __name__ == '__main__':
    main(arm_builder=arms)
