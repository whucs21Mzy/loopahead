"""Matched numerical diagnostic, not a speed claim against native arithmetic.

Both reference and causal wavefront use row-invariant output projections.
The q1 tree additionally uses ordinary DECODE attention; KV split is one in
the common benchmark builder. This defines a different numerical target.
"""
from benchmark_ouro_ordinary_causal import arms as default_arms, summarize as default_summary
from benchmark_q1_tail_sources import main


def arms():
    return [{**arm, 'tree_decode_attention': True,
             'env': {**arm['env'], 'LOOPSPEC_STABLE_PROJECTION':'1',
                     'LOOPSPEC_STABLE_PROJECTION_KIND':'both',
                     'LOOPSPEC_Q1_BLOCK_CAUSAL_GRAPH':'0'}}
            for arm in default_arms() if arm['name'] in (
                'loopspec', 'tree_serial_arena64', 'tree_causal_arena64')]


def summarize(status, records, reference, *, cap):
    result=default_summary(status,records,reference,cap=cap)
    result['numerical_target']='stable o/down projections; single-split DECODE attention'
    result['notes'].append('Different FP32 reduction target: never compare speed or output IDs '
                           'to a reference without the same stable projections.')
    return result


if __name__=='__main__':
    main(arm_builder=arms,family='ouro',report_builder=summarize,
         scope='Ouro causal-wavefront numerical control; changed target, not native arithmetic')
