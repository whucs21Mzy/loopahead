"""Aggregate generated fixed-state evidence; never alter experiment inputs."""
import json
from pathlib import Path
import statistics

repo=Path('/data/mazy/ECHO_loopspec/LOOPSPEC')
runs=[]
measurements=[]
consumers=[]
outputs=[]
for gpu in (8,9):
    root=repo/f'results/ouro_fixed_core_gpu{gpu}_20261003_v2'
    fixed=json.loads((root/'fixed_core_probe/fixed_state.json').read_text())
    parity=json.loads((root/'probe_output_parity.json').read_text())
    assert fixed['live_state_restored_exact'] and parity['diagnostic_vs_joined_output_ids_exact']
    assert len(fixed['measurements'])==48
    rows=[json.loads(line) for line in (root/'fixed_core_probe/consumers.jsonl').read_text().splitlines()]
    valid=[row for row in rows if not row['producer_span_includes_fixed_probe'] and not row['profiler_enabled']]
    consumers.extend(valid)
    measurements.extend(dict(gpu=gpu,**row) for row in fixed['measurements'])
    requests=json.loads((root/'model_outputs.json').read_text())
    outputs.extend(dict(gpu=gpu,**row) for row in requests)
    summaries=json.loads((root/'summary.json').read_text())
    runs.append(dict(gpu=gpu,root=str(root),normal_rows=fixed['normal_rows'],
        prefix=fixed['prefix'],logical_nodes=fixed['logical_tree_nodes'],
        live_state_restored_exact=True,diagnostic_output_ids_unchanged=True,
        fixed_input_sha256=fixed['fixed_input_sha256'],
        kernel_timings=fixed['protocol'],ordinary=[dict(name=r['name'],tok_s=r['tok_s'],
            cycles=sum(x['metrics']['pipeline_cycles'] for x in r['requests']),
            actual_core_batches=r['actual_core_model_batches'],
            ids_equal_loopspec=r['native_output_ids_exact'],
            strict_timing_eligible=r['strict_timing_eligible']) for r in summaries]))

table=[]
for width in (4,8,12,16):
    entry=dict(physical_tree_rows=width)
    for mode in ('split','joined'):
        for scope in ('full_graph','model_and_partition_save'):
            selected=[r for r in measurements if r['physical_tree_rows']==width and
                r['mode']==mode and r['scope']==scope]
            entry[mode+'_'+scope+'_ms']=statistics.median(r['gpu_ms']['median'] for r in selected)
            entry[mode+'_'+scope+'_per_card_ms']={str(gpu):statistics.median(
                r['gpu_ms']['median'] for r in selected if r['gpu']==gpu) for gpu in (8,9)}
            entry[mode+'_'+scope+'_enqueue_ms']=statistics.median(r['enqueue_host_ms']['median'] for r in selected)
    entry['joined_full_minus_model_ms']=entry['joined_full_graph_ms']-entry['joined_model_and_partition_save_ms']
    table.append(entry)

profiles=[]
for gpu in (8,9):
    original=repo/f'results/ouro_fixed_core_gpu{gpu}_20261003_v1/fixed_core_probe/fixed_state.json'
    for p in json.loads(original.read_text())['profiles']:
        total=p['gpu_kernel_total_us']
        gemm=sum(k['total_us'] for k in p['kernels'] if 'gemm' in k['name'].lower())
        attention=sum(k['total_us'] for k in p['kernels'] if '_fwd_kernel_stage' in k['name'])
        profiles.append(dict(gpu=gpu,trace=p['trace'],kernel_calls=p['gpu_kernel_calls'],
            kernel_total_us=total,projection_us=gemm,projection_share=gemm/total,
            attention_us=attention,attention_share=attention/total,
            note='Profiled kernel fingerprint only; v1 event width timings are excluded because profiling changed later graph submission.'))

source=[]
for gpu in (8,9):
    root=repo/f'results/ouro_fixed_core_gpu{gpu}_20261003_v2'
    source.append(json.loads((root/'manifest.json').read_text())['strict_source_digest'])
assert len(set(source))==1
review=dict(scope='Ouro S4/K1 fixed-input fixed-state core cost decomposition, not a new tree-budget accuracy benchmark',
    gpu_ids=[8,9],source_digest=source[0],normal_rows=runs[0]['normal_rows'],
    verification=dict(full_cpu_passed=1265,full_cpu_skipped=223,cpu_subtests=32,
        gpu_kv_indices_passed=27,gpu_kv_indices_device=8,
        diagnostic_output_parity_requests=6,
        timed_samples=sum(r['gpu_ms']['samples'] for r in measurements),
        full_and_model_only_written_hidden_kv_exact=all(r['model_only_matches_full_hidden_kv'] for r in measurements)),
    fixed_logical_nodes=4,live_prefix=runs[0]['prefix'],runs=runs,
    timings_ms=table,profiled_kernel_fingerprints=profiles,
    q1_first_consume=dict(calls=len(consumers),
        model_ready_calls=sum(r['model_ready_at_first_consume'] for r in consumers),
        selection_ready_calls=sum(r['selection_ready_at_first_consume'] for r in consumers),
        host_wait_median_ms=statistics.median(r['consumer_wait_ms'] for r in consumers),
        host_wait_mean_ms=statistics.mean(r['consumer_wait_ms'] for r in consumers),
        host_wait_total_ms=sum(r['consumer_wait_ms'] for r in consumers),
        waiting_over_1ms=sum(r['consumer_wait_ms']>1 for r in consumers),
        scope='Actual diagnostic q1 consumer after ordinary work was queued; excludes the fixed-probe task and all profiler-enabled runs. Query/log instrumentation still makes this not a production throughput arm.'),
    hidden_width_and_mode_max_abs_difference=max(r['hidden_max_error_vs_width4_split'] or 0 for r in measurements),
    limitations=['Four logical nodes with dummy padding; not a candidate-quality comparison.',
        'Only one real early-prefix state per card; not a long-context KV cost bound.',
        'All diagnostic throughput excluded.',
        'Native and joined full outputs differ; observed TPS and cycles do not establish a strict lossless speedup.',
        'Pencil-bag request reaches the 512-token cap despite normal EOS; it is truncated, not an accuracy success.'],
    next_priority='Measure real projection operands and alternative small-row kernels for actual combined ordinary+tree widths, retaining node budget; do not presume that width<=16 is faster (12 padded tree rows are slower than 16 in this state). Then consider norm/pointwise fusion. Do not prioritize more state-mapping/H2D changes or equate fewer cycles with a proved lossless speedup.',
    defaults_changed=False)
path=repo/'results/ouro_fixed_core_latency_20261003_review.json'
path.write_text(json.dumps(review,ensure_ascii=False,indent=2))
(repo/'results/ouro_fixed_core_latency_20261003_outputs.json').write_text(json.dumps(outputs,ensure_ascii=False,indent=2))
print(json.dumps(review,ensure_ascii=False,indent=2))
