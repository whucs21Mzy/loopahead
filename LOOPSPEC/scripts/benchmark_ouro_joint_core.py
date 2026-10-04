"""Ouro default causal chains, with separate vs split vs joined q1 core.

Keep numerical parity visible without aborting on already known BF16 drift.
Missing records, runtime errors or absent joint work still abort. Only exact
matched-output pairs qualify as strict throughput comparisons.
"""
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

from benchmark_chat_exploration import REPO, candidate, run_one, source_digest, write_json
from benchmark_ouro_ordinary_causal import summarize as ordinary_summary
from benchmark_q1_continuous_coverage import source_files, strict_source_digest, assert_frozen
from benchmark_q1_tail_sources import parse_args, ALLOWED_GPUS
from run_q1_coverage_when_idle import assert_gpu_idle


def arms():
    common={'LOOPSPEC_Q1_TREE_CONTINUOUS_LEDGER':'1',
            'LOOPSPEC_Q1_TREE_ROOT_POLICY':'reliable','LOOPSPEC_Q1_TREE_SURVIVAL_LEDGER':'1',
            'LOOPSPEC_Q1_BLOCK_CAUSAL_GRAPH':'0'}
    # WIDE/START/ROWS/BIRTHS are intentionally absent: exercise server defaults.
    def tree(name,**kwargs):
        return candidate(name,K=1,depth=6,warmup=0,history_support=1,
            env={**common,**kwargs.pop('env',{})},**kwargs)
    capture={'LOOPSPEC_OURO_JOINT_Q1_CAPTURE':'1','LOOPSPEC_OURO_JOINT_Q1_MAX_NORMAL':'16'}
    def joint(name,core_mode,**kwargs):
        return tree(name,tree_decode_attention=True,env={**capture,
            'LOOPSPEC_OURO_JOINT_Q1_CORE':core_mode,**kwargs.pop('env',{})},**kwargs)
    return [candidate('loopspec',arm='loopspec',K=1,updates='',env={
                'LOOPSPEC_Q1_TREE_CONTINUOUS_LEDGER':'1'}),
        tree('causal_default'),joint('decode_tree','off'),
        joint('joint_split','split'),joint('joint_joined','joined'),
        joint('joint_check','joined',env={'LOOPSPEC_OURO_JOINT_Q1_CHECK':'1'}),
        joint('decode_tree8','off',nodes=8,mode='online8'),
        joint('joint_joined8','joined',nodes=8,mode='online8')]


def summarize(status,records,reference,cap):
    report=ordinary_summary(status,records,reference,cap=cap)
    keys={k for row in records for k in row['metrics'] if k.startswith('joint_core_')}
    report['joint_core']={k:(max if k.endswith('_error') else sum)(
        row['metrics'].get(k,0) for row in records) for k in sorted(keys)}
    report['actual_core_model_batches']=report['ordinary_plus_tree_core_batches']-report['joint_core'].get(
        'joint_core_model_batches_saved',0)
    report['native_output_ids_exact']=report['parity_exact']
    report['strict_timing_eligible']=report['eligible'] and status['spec']['env'].get(
        'LOOPSPEC_OURO_JOINT_Q1_CHECK','0')!='1' and not status['spec']['env'].get(
        'LOOPSPEC_OURO_CORE_PROBE_DIR') and not status['spec']['env'].get(
        'LOOPSPEC_OURO_PROJECTION_PROBE_DIR') and not status['spec']['env'].get(
        'LOOPSPEC_OURO_QKV_CORE_PROBE_DIR') and not status['spec']['env'].get(
        'LOOPSPEC_OURO_ROPE_CORE_PROBE_DIR')
    report['notes'].append('Numerical mismatches retained, never counted as strict lossless speedups; CHECK is diagnostic only.')
    return report


def main(*, arm_builder=arms):
    args=parse_args(arm_builder=arm_builder)
    if args.dry_run:
        raise ValueError('Use command-generation CPU tests; this runner executes bounded experiments.')
    digest=strict_source_digest()
    if args.expected_source_digest:
        assert_frozen(args.expected_source_digest)
    root=args.root.resolve()
    root.mkdir(parents=True,exist_ok=False)
    previous=REPO/'results/chat_deep_exploration_gpu589_20261002'
    for filename in ('cases.json','ouro_prompts.json','raven_prompts.json'):
        shutil.copyfile(previous/filename,root/filename)
    if max(args.ids)>=len(json.loads((root/'ouro_prompts.json').read_text())):
        raise ValueError('prompt ID outside frozen manifest')
    archive=root/'source.tar.gz'
    with tarfile.open(archive,'w:gz') as output:
        for path in source_files(): output.add(path,arcname=str(path.relative_to(REPO)),recursive=False)
    assert_frozen(digest)
    write_json(root/'manifest.json',dict(source_digest=source_digest(),strict_source_digest=digest,
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),specs=args.specs,
        gpu=args.gpu,prompt_ids=args.ids,max_new_tokens=args.cap,rounds=args.rounds,
        normal_eos=True,numerical_parity_required_for_strict_speedup=True))
    reports=[]
    reference=split=None
    for spec in args.specs:
        assert_frozen(digest)
        if args.require_idle_before_arm: assert_gpu_idle(args.gpu,allowed_gpus=ALLOWED_GPUS)
        status,records=run_one(root,args.gpu,'ouro',spec,'screen',args.rounds,args.ids,args.cap)
        assert_frozen(digest)
        report=summarize(status,records,reference,args.cap)
        if split is not None:
            report['split_output_ids_exact']=ordinary_summary(status,records,split,cap=args.cap)['parity_exact']
        reports.append(report)
        write_json(root/'summary.json',reports)
        print(json.dumps({k:report.get(k) for k in ('name','tok_s','native_output_ids_exact',
            'split_output_ids_exact','actual_core_model_batches')}),flush=True)
        if status['returncode'] or not status['records_complete'] or not report['continuous_ledger_present']:
            raise RuntimeError('incomplete/failed Ouro joint arm: '+spec['name'])
        if spec['name'].startswith('joint_') and not report['joint_core'].get('joint_core_calls'):
            raise RuntimeError('joint arm executed no shared core: '+spec['name'])
        if spec['arm']=='loopspec': reference=records
        if spec['name']=='joint_split': split=records
    write_json(root/'complete.json',dict(completed=True,source_integrity=True,
        all_native_ids_exact=all(r['native_output_ids_exact'] is not False for r in reports)))


if __name__=='__main__': main()
