"""Ouro q1 accepted-chain -> ordinary remaining loops -> ordered FINAL commits.

Same GPU, official chat, normal EOS, fresh LoopSpec reference; no forced
repetition. Freeze sources and compare every output ID before claiming speed.
The two arena64 arms differ only in scheduling (START off versus always).
"""
from benchmark_chat_exploration import candidate
from benchmark_q1_continuous_coverage import summarize as coverage_summary
from benchmark_q1_tail_sources import main


def arms():
    ledger = {'LOOPSPEC_Q1_TREE_CONTINUOUS_LEDGER':'1'}
    common = {**ledger, 'LOOPSPEC_Q1_TREE_ROOT_POLICY':'reliable',
              'LOOPSPEC_Q1_TREE_SURVIVAL_LEDGER':'1'}
    wide = {**common, 'LOOPSPEC_OURO_ORDINARY_CAUSAL_WIDE':'1',
            'LOOPSPEC_OURO_ORDINARY_CAUSAL_ROWS':'64',
            'LOOPSPEC_OURO_ORDINARY_CAUSAL_BIRTHS':'full'}
    def tree(name, **kwargs):
        return candidate(name, K=1, depth=6, warmup=0, history_support=1,
                         env=kwargs.pop('env',dict(common)), **kwargs)
    return [candidate('loopspec',arm='loopspec',K=1,updates='',env=ledger),
            tree('tree_serial',env={**common,'LOOPSPEC_OURO_ORDINARY_CAUSAL_WIDE':'0'}),
            tree('tree_serial_arena64',env={**wide,'LOOPSPEC_OURO_ORDINARY_CAUSAL_START':'off'}),
            tree('tree_causal_arena64',env={**wide,'LOOPSPEC_OURO_ORDINARY_CAUSAL_START':'always'}),
            tree('independent_block',mode='online16commit',block_min=3)]


def summarize(status, records, reference, *, cap):
    report=coverage_summary(status,records,reference,cap=cap)
    names=('ordinary_core_model_batches','ordinary_core_graph_launches',
           'ordinary_causal_births','ordinary_causal_same_stage_rows',
           'ordinary_causal_extra_finals','ordinary_causal_batched_commits',
           'ordinary_causal_cached_birth_batches','q1_tree_target_rows')
    report['work']={name:sum(row['metrics'].get(name,0) for row in records) for name in names}
    report['max_cached_birth_width']=max((row['metrics'].get(
        'ordinary_causal_max_cached_birth_width',0) for row in records),default=0)
    report['ordinary_plus_tree_core_batches']=report['work']['ordinary_core_model_batches'] + sum(
        row['metrics'].get('q1_total_forward_passes',row['metrics'].get('q1_tree_calls',0))
        for row in records) * status['spec']['K']
    report['notes']=[note for note in report['notes'] if 'not instrumented' not in note]
    spec=status['spec']
    tree_note=(f"Ouro S4/K1; tree nodes={spec['nodes']}, depth={spec['depth']}, gate={spec['gate']}."
               if spec['arm']=='fusion' else 'Ouro S4/K1 native control; no q1 tree.')
    report['notes'] += [tree_note,
        'Every cached node completes all remaining loops before ordered parent-FINAL commitment.',
        'Core-batch proxy excludes independent block verification work, if that arm is enabled.',
        'The arena64 pair isolates scheduling; tree_serial also measures wide graph arena overhead.']
    return report


if __name__=='__main__':
    main(arm_builder=arms,family='ouro',report_builder=summarize,
         scope='Ouro causal ordinary remaining-loop chain, not independent TARGET_VERIFY blocks')
