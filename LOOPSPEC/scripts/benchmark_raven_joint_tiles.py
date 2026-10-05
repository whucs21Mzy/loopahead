"""Uninstrumented throughput A/B of measured joint-core M16 physical widths.

Fresh matched LoopSpec and old/new fusion each round; reverse fusion order
on alternate rounds. Same target S/K, tree budget, attention and normal EOS.
Only joined core projections at explicitly measured widths change tiles.
The optional CPU ledger is identical in both fusion arms; no GPU readback,
fixed-state replay, extra forward or diagnostic synchronization is enabled.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from benchmark_chat_exploration import REPO, run_one, source_digest, write_json
from benchmark_q1_continuous_coverage import assert_frozen, source_files, strict_source_digest
from benchmark_raven_core_efficiency import specs as core_specs, with_numeric_kernels, work_report
from benchmark_raven_final_work import make_manifest
from run_q1_coverage_when_idle import assert_gpu_idle
from sglang_recurrent.loopspec.joint_core import parse_m16_widths

FLAG = 'LOOPSPEC_RAVEN_JOINT_Q1_M16_WIDTHS'
DEFAULT_WIDTHS = '22,23,24,25,26,28,30'


def arms(model, *, context_length=2048, widths=DEFAULT_WIDTHS):
    parse_m16_widths(widths)
    choices = {row['name']: row for row in core_specs(model, context_length=context_length)}
    base = choices['fusion_K4_joint24']
    common = {**base['env'], 'LOOPSPEC_RAVEN_JOINT_Q1_TILE_LEDGER': '1'}
    result = [dict(choices['loopspec_K4'], env={**choices['loopspec_K4']['env'], FLAG: ''}),
        dict(base, name='fusion_tile_native', env={**common, FLAG: ''}),
        dict(base, name='fusion_tile_widths', env={**common, FLAG: widths})]
    return with_numeric_kernels(result)


def tile_work(spec, records, prompt_ids):
    widths = parse_m16_widths(spec['env'].get(FLAG, ''))
    totals, changed = {}, 0
    for row in records:
        if row['prompt_id'] not in prompt_ids:
            continue
        metrics = row['metrics']
        if spec['arm'] != 'fusion':
            continue
        if set(json.loads(metrics['joint_core_tile_m16_widths'])) != widths:
            raise ValueError('serving joint tile policy does not match benchmark spec')
        histogram = json.loads(metrics['joint_core_tile_width_counts'])
        if (sum(value[0] for value in histogram.values()) != metrics['joint_core_graph_launches']
                or sum(value[1] for value in histogram.values()) != metrics['joint_core_batches']):
            raise ValueError('tile ledger does not cover all actual joint graph work')
        for key, values in histogram.items():
            shape, tile = key.split(':')
            width = sum(map(int, shape.split('+')))
            if width in widths:
                if tile != 'M16':
                    raise ValueError('measured joint width did not use M16')
                changed += values[0]
            counts = totals.setdefault(key, [0,0,0])
            for i, value in enumerate(values): counts[i] += value
    calls = sum(value[0] for value in totals.values())
    return dict(count_fields=['graph_calls','core_iterations','physical_row_iterations'],
                width_tile_counts=totals,joint_calls=calls,m16_override_calls=changed,
                m16_override_call_fraction=changed/calls if calls else 0.)


def compare(reports, round_reports):
    by_name = {row['name']: row for row in reports}
    old, new = (by_name[name]['validated_output'] for name in ('fusion_tile_native','fusion_tile_widths'))
    eligible = all(row['validated_output']['eligible'] for row in reports)
    ratio = new['tok_s']/old['tok_s'] if eligible else None
    paired = []
    for round_id, rows in enumerate(round_reports):
        index = {row['name']:row['validated_output'] for row in rows}
        paired.append(dict(round=round_id, order=[row['name'] for row in rows],
            tok_s={name:value['tok_s'] for name,value in index.items()},
            new_vs_old_ratio=index['fusion_tile_widths']['tok_s']/index['fusion_tile_native']['tok_s']))
    return dict(timing_eligible=eligible, pooled_new_vs_old_ratio=ratio,
        pooled_gain_percent=(ratio-1)*100 if ratio is not None else None,
        stable_3_percent_gain=eligible and all(row['new_vs_old_ratio']>1.03 for row in paired),
        cycles_unchanged=old['cycles']==new['cycles'],
        core_batches_unchanged=old['actual_core_batches']==new['actual_core_batches'],
        core_rows_unchanged=old['actual_core_row_iterations']==new['actual_core_row_iterations'],
        paired_rounds=paired,
        notes=['Normal EOS; baseline-defined periodic prompts excluded from primary TPS, raw outputs retained.',
               'Alternating old/new fusion order, fresh server and matched LoopSpec each round.',
               'Only explicitly measured physical joint widths switch to M16; other graphs stay native.',
               'No microbenchmark time is converted into an end-to-end throughput claim.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--gpu',type=int,choices=[i for i in range(10) if i!=6],default=9)
    parser.add_argument('--cap',type=int,default=256)
    parser.add_argument('--rounds',type=int,default=2)
    parser.add_argument('--context-length',type=int,default=2048)
    parser.add_argument('--widths',default=DEFAULT_WIDTHS)
    parser.add_argument('--dry-run',action='store_true')
    args = parser.parse_args()
    if args.cap<32 or args.rounds<2 or not parse_m16_widths(args.widths):
        parser.error('cap >=32, at least two paired rounds and nonempty widths required')
    model, root = args.model.resolve(), args.root.resolve()
    config = json.loads((model/'config.json').read_text())
    cases = make_manifest(model)
    needed = max(len(row['input_ids']) for row in cases)+args.cap+64
    maximum = config.get('max_position_embeddings',config.get('block_size'))
    if not needed<=args.context_length<=maximum:
        parser.error(f'context capacity must be in [{needed},{maximum}]')
    selected = arms(model,context_length=args.context_length,widths=args.widths)
    root.mkdir(parents=True,exist_ok=False)
    write_json(root/'raven_prompts.json',cases)
    digest = strict_source_digest()
    with tarfile.open(root/'source.tar.gz','w:gz') as archive:
        for path in source_files(): archive.add(path,arcname=str(path.relative_to(REPO)),recursive=False)
    write_json(root/'manifest.json',dict(model=str(model),config=config,gpu=args.gpu,
        cap=args.cap,rounds=args.rounds,specs=selected,normal_eos=True,
        source_digest=source_digest(),strict_source_digest=digest,
        archive_sha256=hashlib.sha256((root/'source.tar.gz').read_bytes()).hexdigest(),scope=__doc__))
    if args.dry_run:
        print(json.dumps(dict(root=str(root),names=[row['name'] for row in selected])))
        return
    accumulated = {spec['name']:[] for spec in selected}
    round_reports = []
    for round_id in range(args.rounds):
        order = [selected[0],*(selected[1:] if round_id%2==0 else reversed(selected[1:]))]
        reference, current = None, []
        for spec in order:
            assert_frozen(digest)
            assert_gpu_idle(args.gpu,allowed_gpus=(args.gpu,))
            status, raw = run_one(root,args.gpu,'joint_tiles',spec,f'round_{round_id}',1,
                                  list(range(len(cases))),args.cap)
            assert_frozen(digest)
            if status['returncode'] or not status['records_complete']:
                raise RuntimeError(f'incomplete tile throughput arm: {spec["name"]}')
            rows = [dict(row,source_round=row['round'],round=round_id) for row in raw]
            report = work_report(spec,rows,reference,config,cases)
            report['tile_work'] = tile_work(spec,rows,report['validated_output']['prompt_ids'])
            if spec['arm']=='fusion' and report['parity_exact'] is not True:
                raise RuntimeError('tile throughput arm changed full target output IDs')
            accumulated[spec['name']].extend(rows)
            current.append(report)
            write_json(root/f'round_{round_id}.json',current)
            print(json.dumps(dict(round=round_id,name=spec['name'],validated_output=report['validated_output'],
                                  tile_work=report['tile_work']),ensure_ascii=False),flush=True)
            if spec['arm']=='loopspec': reference=rows
        round_reports.append(current)
    reference = accumulated[selected[0]['name']]
    reports = []
    for spec in selected:
        rows = accumulated[spec['name']]
        report = work_report(spec,rows,None if spec['arm']=='loopspec' else reference,config,cases)
        report['tile_work'] = tile_work(spec,rows,report['validated_output']['prompt_ids'])
        reports.append(report)
        write_json(root/(spec['name']+'_outputs.json'),rows)
        (root/(spec['name']+'_outputs.txt')).write_text('\n\n'.join(
            f'===== round {row["round"]}, {cases[row["prompt_id"]]["name"]} =====\n{row["text"]}' for row in rows))
    write_json(root/'summary.json',reports)
    write_json(root/'tile_comparison.json',compare(reports,round_reports))
    write_json(root/'complete.json',dict(completed=True,source_integrity=True,full_output_parity=True))


if __name__=='__main__': main()
