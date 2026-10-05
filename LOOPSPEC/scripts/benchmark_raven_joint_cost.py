"""Real-width, fixed-state joint K cost diagnostic, with fresh output controls.

Normal EOS, full target loops, unchanged q1 tree budget and numerical kernels.
The diagnostic request's TPS is NEVER eligible. Recommendations compare K
graphs with identical packing/KV but one vs two model partitions, not streams.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import tarfile

from benchmark_chat_exploration import REPO, run_one, source_digest, write_json
from benchmark_q1_continuous_coverage import assert_frozen, source_files, strict_source_digest
from benchmark_raven_core_efficiency import specs as core_specs, with_numeric_kernels, work_report
from benchmark_raven_final_work import make_manifest
from run_q1_coverage_when_idle import assert_gpu_idle


def arms(model, root, *, context_length=2048, repeats=8, limit=32, probe_kind='grouping'):
    if probe_kind not in ('grouping', 'tiles'):
        raise ValueError('unknown joint cost probe kind')
    choices = {row['name']: row for row in core_specs(model, context_length=context_length)}
    base = choices['fusion_K4_joint24']
    probe = dict(base, name='joint24_cost_probe', env={**base['env'],
        'LOOPSPEC_RAVEN_JOINT_COST_DIR': str((root/'fixed_cost').resolve()),
        'LOOPSPEC_RAVEN_JOINT_COST_REPEATS': str(repeats),
        'LOOPSPEC_RAVEN_JOINT_COST_LIMIT': str(limit),
        'LOOPSPEC_RAVEN_JOINT_COST_KIND': probe_kind})
    return with_numeric_kernels([choices['loopspec_K4'], choices['fusion_K4_native_prefix'], base, probe])


def measurement_index(case, modes):
    if not case['live_state_restored_exact']:
        raise ValueError('unrestored fixed-state case')
    index = {}
    for row in case['measurements']:
        key = row['scope'], row['mode'], row['repeat_round']
        if key in index or row['gpu_ms']['samples'] < 3:
            raise ValueError('duplicate or undersampled cost measurement')
        value = row['gpu_ms']['median']
        if not math.isfinite(value) or value <= 0:
            raise ValueError('finite positive GPU cost required')
        index[key] = row
    expected = {(scope,mode,repeat) for scope in ('K_full','step_full','step_model')
                for mode in modes for repeat in range(3)}
    if index.keys() != expected:
        raise ValueError('incomplete fixed-state scope/mode/round matrix')
    return index


def summarize_cost(report, *, margin=.03):
    if not report.get('diagnostic_only') or report.get('timing_eligible') is not False:
        raise ValueError('cost report must be diagnostic-only')
    if not 0 <= margin < 1:
        raise ValueError('invalid conservative selection margin')
    modes = tuple(report.get('modes', ('joined','split')))
    if modes not in (('joined','split'), ('joined','split','parallel')):
        raise ValueError('unknown cost control modes')
    observed = {tuple(row[key] for key in ('normal','tree','prefix_upper')): row['calls']
                for row in report['observations']}
    decisions, grouped = [], defaultdict(list)
    for case in report['cases']:
        index = measurement_index(case, modes)
        identical = all(index[scope,'joined',repeat]['output_hidden_kv_sha256'] ==
                        index[scope,mode,repeat]['output_hidden_kv_sha256']
                        for scope in ('K_full','step_full','step_model') for repeat in range(3) for mode in modes)
        costs = {scope: {mode: statistics.median(index[scope,mode,repeat]['gpu_ms']['median']
                     for repeat in range(3)) for mode in modes}
                 for scope in ('K_full','step_full','step_model')}
        winners = [mode for mode in modes if all(
            index['K_full',mode,r]['gpu_ms']['median'] < index['K_full',other,r]['gpu_ms']['median']*(1-margin)
            for r in range(3) for other in modes if other != mode)]
        action = ('numerical_mismatch' if not identical else winners[0] if winners else 'uncertain_keep_current')
        row = dict(signature=case['signature'], normal=case['normal'], tree=case['tree'],
            prefix=case['prefix'], start_stages=case['start_stages'],
            actual_tree_nodes=case['actual_tree_nodes'], observed_calls=observed.get(tuple(case['signature']),0),
            costs_ms=costs, joined_vs_split_K_ratio=costs['K_full']['joined']/costs['K_full']['split'],
            joined_vs_parallel_K_ratio=(costs['K_full']['joined']/costs['K_full']['parallel']
                                       if 'parallel' in modes else None),
            hidden_KV_bits_exact=identical, recommendation=action)
        decisions.append(row)
        grouped[case['normal'],case['tree']].append(row)
    shapes = []
    for (normal,tree), rows in sorted(grouped.items()):
        actions = {row['recommendation'] for row in rows}
        action = next(iter(actions)) if len(actions)==1 else 'context_dependent_keep_current'
        shapes.append(dict(normal=normal, tree=tree, recommendation=action,
                           measured_prefix_buckets=len(rows), observed_calls=sum(row['observed_calls'] for row in rows)))
    return dict(diagnostic_only=True, timing_eligible=False, margin=margin,
        identity=report['identity'], cases=decisions, shape_recommendations=shapes,
        observed_calls=sum(observed.values()), measured_calls=sum(r['observed_calls'] for r in decisions),
        notes=['Only isolated GPU costs; not an end-to-end speedup prediction.',
               'Both controls retain the same native attention packing and all K iterations.',
               'Split is serial model partitioning. Parallel forks model partitions after common packing, '
               'joins before each next role, and is NOT the original independent two-stream fallback.',
               'One actual state per width/prefix bucket; three interleaved timing rounds are not three prompts.',
               'A shape recommendation requires the same >=3% winner in all sampled rounds/contexts.'])


def summarize_tiles(report, *, margin=.03):
    """Paired M16/M32 costs at the SAME real state, not a synthetic GEMM sum."""
    modes = ('native', 'm16', 'm32')
    if (not report.get('diagnostic_only') or report.get('timing_eligible') is not False
            or report.get('kind') != 'tiles' or tuple(report.get('modes', ())) != modes
            or not 0 <= margin < 1):
        raise ValueError('expected a diagnostic-only fixed-state tile report')
    policy = report['identity']['numeric_env']['LOOPSPEC_RAVEN_SMALL_GEMM_TILE']
    if policy not in ('16', 'adaptive32'):
        raise ValueError('unknown native projection policy')
    observed = {tuple(row[key] for key in ('normal','tree','prefix_upper')): row['calls']
                for row in report['observations']}
    decisions = []
    for case in report['cases']:
        index = measurement_index(case, modes)
        rows = case['normal']+case['tree']
        if case['physical_rows'] != rows:
            raise ValueError('physical width changed in tile control')
        native_tile = 32 if policy == 'adaptive32' and 16 < rows <= 32 else 16
        expected_tiles = dict(native=native_tile, m16=16, m32=32)
        for scope in ('K_full','step_full','step_model'):
            reference = None
            for mode in modes:
                audit = case['projection_launch_audit'][scope][mode]
                if (not audit or not any(row['family']=='gemm' for row in audit)
                        or any(row['rows']!=rows or row['tile']!=expected_tiles[mode]
                               or row['launches']<1 for row in audit)):
                    raise ValueError('requested projection tile/width was not actually captured')
                signature = sorted((row['family'], row['rows'], row['input_features'],
                                    row['output_features'], row['launches']) for row in audit)
                if reference is not None and signature != reference:
                    raise ValueError('projection work changed across tile controls')
                reference = signature
        identical = all(index[scope,'native',repeat]['output_hidden_kv_sha256'] ==
                        index[scope,mode,repeat]['output_hidden_kv_sha256']
                        for scope in ('K_full','step_full','step_model') for repeat in range(3) for mode in modes)
        costs = {scope: {mode: statistics.median(index[scope,mode,r]['gpu_ms']['median']
                    for r in range(3)) for mode in modes} for scope in ('K_full','step_full','step_model')}
        winners = [mode for mode,other in (('m16','m32'),('m32','m16')) if all(
            index['K_full',mode,r]['gpu_ms']['median'] < index['K_full',other,r]['gpu_ms']['median']*(1-margin)
            for r in range(3))]
        decisions.append(dict(signature=case['signature'],normal=case['normal'],tree=case['tree'],
            physical_rows=rows,prefix=case['prefix'],start_stages=case['start_stages'],K=case['K'],
            input_sha256=case['input_sha256'],actual_tree_nodes=case['actual_tree_nodes'],native_tile=native_tile,
            observed_calls=observed.get(tuple(case['signature']),0),costs_ms=costs,
            m32_over_m16_K_ratio=costs['K_full']['m32']/costs['K_full']['m16'],
            native_over_matching_tile_K_ratio=costs['K_full']['native']/costs['K_full'][f'm{native_tile}'],
            hidden_KV_bits_exact=identical,projection_work_audited=True,
            recommendation=('numerical_mismatch' if not identical else winners[0] if winners else 'uncertain_keep_current')))
    return dict(diagnostic_only=True,timing_eligible=False,kind='tiles',margin=margin,
        identity=report['identity'],cases=decisions,
        observed_calls=sum(observed.values()),measured_calls=sum(row['observed_calls'] for row in decisions),
        notes=['Every within-case comparison restores the same REAL hidden/KV/roles/inputs before replay.',
               'Only projection M tiles change. Native attention, row count, staging and all K loops remain fixed.',
               'Actual standard GEMM and two-source adapter launch shapes/tiles are audited during private capture.',
               'Across different cases, prefix/KV/stages differ; do not attribute cross-case deltas solely to tiles.',
               'These are isolated GPU event costs, not end-to-end TPS. Production defaults are unchanged.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--gpu', type=int, choices=[i for i in range(10) if i != 6], default=9)
    parser.add_argument('--context-length', type=int, default=2048)
    parser.add_argument('--cap', type=int, default=256)
    parser.add_argument('--repeats', type=int, default=8)
    parser.add_argument('--limit', type=int, default=32)
    parser.add_argument('--probe-kind', choices=('grouping','tiles'), default='grouping')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.cap < 32 or not 3 <= args.repeats <= 40 or not 1 <= args.limit <= 128:
        parser.error('invalid cap/repeats/limit')
    model, root = args.model.resolve(), args.root.resolve()
    config = json.loads((model/'config.json').read_text())
    cases = make_manifest(model)
    maximum = config.get('max_position_embeddings',config.get('block_size'))
    needed = max(len(row['input_ids']) for row in cases)+args.cap+64
    if not needed <= args.context_length <= maximum:
        parser.error(f'context capacity must be in [{needed},{maximum}]')
    selected = arms(model, root, context_length=args.context_length, repeats=args.repeats, limit=args.limit,
                    probe_kind=args.probe_kind)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root/'raven_prompts.json', cases)
    digest = strict_source_digest()
    with tarfile.open(root/'source.tar.gz','w:gz') as archive:
        for path in source_files():
            archive.add(path, arcname=str(path.relative_to(REPO)), recursive=False)
    write_json(root/'manifest.json', dict(model=str(model), config=config, gpu=args.gpu,
        specs=selected, source_digest=source_digest(), strict_source_digest=digest,
        archive_sha256=hashlib.sha256((root/'source.tar.gz').read_bytes()).hexdigest(),
        normal_eos=True, cap=args.cap, rounds=1, probe_kind=args.probe_kind, scope=__doc__))
    if args.dry_run:
        print(json.dumps(dict(root=str(root),names=[row['name'] for row in selected])))
        return
    reports, reference, joined_reference = [], None, None
    for spec in selected:
        assert_frozen(digest)
        assert_gpu_idle(args.gpu, allowed_gpus=(args.gpu,))
        status, rows = run_one(root,args.gpu,'joint_cost',spec,'matched',1,list(range(len(cases))),args.cap)
        assert_frozen(digest)
        if status['returncode'] or not status['records_complete']:
            raise RuntimeError(f'incomplete cost arm: {spec["name"]}')
        report = work_report(spec,rows,reference,config,cases)
        diagnostic = 'LOOPSPEC_RAVEN_JOINT_COST_DIR' in spec['env']
        if diagnostic:
            report['diagnostic_only'] = True
            report['timing_eligible'] = report['validated_output']['eligible'] = False
            report['validated_output']['speedup_vs_matched_loopspec'] = None
            gold = {(row['round'],row['prompt_id']):row for row in joined_reference}
            exact = all(row['output_ids']==gold[row['round'],row['prompt_id']]['output_ids'] and
                        row['prompt_token_ids']==gold[row['round'],row['prompt_id']]['prompt_token_ids'] for row in rows)
            report['diagnostic_vs_joined_output_ids_exact'] = exact
            if not exact:
                raise RuntimeError('cost diagnostic changed complete joined output IDs')
        reports.append(report)
        write_json(root/'summary.json',reports)
        write_json(root/(spec['name']+'_outputs.json'),rows)
        (root/(spec['name']+'_outputs.txt')).write_text('\n\n'.join(
            f'===== round {row["round"]}, {cases[row["prompt_id"]]["name"]} =====\n{row["text"]}' for row in rows))
        print(json.dumps(dict(name=spec['name'],diagnostic_only=diagnostic,
            parity=report['parity_exact'],validated_output=report['validated_output']),ensure_ascii=False),flush=True)
        if spec['arm']=='loopspec': reference = rows
        if spec['name']=='fusion_K4_joint24': joined_reference = rows
    costs = json.loads((root/'fixed_cost/fixed_cost.json').read_text())
    summarize = summarize_tiles if args.probe_kind=='tiles' else summarize_cost
    write_json(root/'cost_summary.json',summarize(costs))
    write_json(root/'complete.json',dict(completed=True,source_integrity=True,diagnostic_output_parity=True))


if __name__=='__main__':
    main()
