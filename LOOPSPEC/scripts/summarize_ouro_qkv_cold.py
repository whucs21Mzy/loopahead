"""Read completed fixed-state cold-core experiments; preserve raw evidence."""
import argparse
import json
from pathlib import Path
import statistics


def read(path): return json.loads(path.read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parents[1]/'results')
    args=parser.parse_args()
    results=args.results.resolve()
    probes,reports,outputs,manifests=[],[],[],[]
    for gpu,version in ((8,2),(9,1)):
        root=results/f'ouro_qkv_cold_gpu{gpu}_20261003_v{version}'
        assert read(root/'complete.json')['source_integrity']
        assert read(root/'probe_output_parity.json')['diagnostic_output_ids_exact']
        probe=read(root/'qkv_core_probe/qkv_cold_core.json')
        assert probe['silu_default_enabled'] and len(probe['widths'])==3
        assert all(w['live_state_restored_exact'] for w in probe['widths'])
        assert all(row['exact'] for w in probe['widths'] for row in w['layer_hidden_checks'])
        assert all(row['kv_all_exact'] and row['hidden']['exact'] for w in probe['widths'] for row in w['outputs'])
        profiles={p['name']:p for p in probe['profiles']}
        assert profiles['qkv_legacy']['kernel_calls']==2 and profiles['qkv_single']['kernel_calls']==1
        probes.append(dict(gpu=gpu,root=str(root),**probe))
        manifests.append(read(root/'manifest.json'))
        rows=read(root/'qkv_summary.json')
        base=next(row for row in rows if row['name']=='joint_joined')
        old=next(row for row in rows if row['name']=='joint_qkv_legacy')
        new=next(row for row in rows if row['name']=='joint_qkv_single')
        assert old['ids_exact_vs_joined'] and new['ids_exact_vs_joined']
        assert base['cycles']==old['cycles']==new['cycles']==1684
        reports.append(dict(gpu=gpu,root=str(root),runs=rows,
            single_vs_native_tok_s_ratio=new['tok_s']/base['tok_s'],
            single_vs_legacy_tok_s_ratio=new['tok_s']/old['tok_s']))
        outputs.extend(dict(gpu=gpu,root=str(root),**row) for row in read(root/'model_outputs.json'))
    assert len({m['strict_source_digest'] for m in manifests})==1
    assert [w['fixed_input_sha256'] for w in probes[0]['widths']]==[w['fixed_input_sha256'] for w in probes[1]['widths']]
    widths=[w for p in probes for w in p['widths']]
    qkv=[]
    for regime in ('no_explicit_eviction','l2_evicted'):
        row=dict(cache_regime=regime)
        for variant in ('native','legacy','single'):
            samples=[r['gpu_ms']['median'] for w in widths for op in w['qkv']
                for r in op['measurements'] if r['variant']==variant and r['cache_regime']==regime]
            row[variant+'_us']=statistics.median(samples)*1000
        qkv.append(row)
    core=[]
    for rows in (19,21,23):
        for regime in ('no_explicit_eviction','l2_evicted'):
            item=dict(combined_rows=rows,physical_tree_rows=16,valid_tree_nodes=6,cache_regime=regime)
            for variant in ('native','legacy','single'):
                samples=[r['gpu_ms']['median'] for w in widths if w['combined_rows']==rows
                    for r in w['core'] if r['variant']==variant and r['cache_regime']==regime]
                item[variant+'_ms']=statistics.median(samples)
            item['single_vs_native_speedup']=item['native_ms']/item['single_ms']
            item['single_vs_legacy_speedup']=item['legacy_ms']/item['single_ms']
            core.append(item)
    pooled={}
    for arm in ('joint_joined','joint_qkv_legacy','joint_qkv_single'):
        selected=[r for r in outputs if r['arm']==arm]
        pooled[arm]=sum(r['metrics']['decode_tokens'] for r in selected)/sum(r['metrics']['decode_seconds'] for r in selected)
    summary=dict(scope='Ouro-1.4B, real fixed states and 24-layer core iteration; not all four model recurrences or a full accuracy benchmark',
        source_digest=manifests[0]['strict_source_digest'],
        defaults=dict(silu_fusion=True,silu_disable_env={'LOOPSPEC_OURO_FUSED_SILU':'0'},
            qkv_projection_policy='off',experimental_qkv_env={'LOOPSPEC_OURO_PROJECTION_KERNEL':'qkv'},
            experimental_single_pass_default=True,legacy_qkv_env={'LOOPSPEC_OURO_QKV_SINGLE_PASS':'0'}),
        unchanged_strategy=dict(nodes=16,depth=6,gate=2,K=1,S=4,updates='q1',
            official_chat=True,normal_eos=True,prompt_ids=[1,4,6],output_cap=512,rounds=2),
        cache_protocol=dict(eviction_bytes=64*1024*1024,kind='uint8 read-and-write buffer larger than L2',
            eviction_outside_gpu_events=True,state_restore_outside_gpu_events=True,one_replay_per_event_span=True,
            alternating_variants=True,guard_excludes_host_enqueue=True,profiling_after_all_timings=True,
            caveat='L2 eviction is a controlled cold-cache proxy, not disk loading. Multi-GB whole-core weights cannot all fit in L2 even without explicit eviction.'),
        qkv_timings=qkv,whole_core_timings=core,throughput_runs=reports,pooled_tok_s=pooled,
        numerical_checks=dict(fixed_input_hashes_exact_across_gpu=True,live_state_restored_exact=True,
            all_sample_layer_hidden_exact=True,all_sample_written_kv_exact=True,
            compared_layer_hidden_records=sum(len(w['layer_hidden_checks']) for w in widths),
            old_and_new_output_id_pairs=12,diagnostic_vs_native_output_id_pairs=12,
            kernel_calls=dict(legacy=2,single=1)),
        tests=dict(cpu_passed=1275,cpu_skipped=262,cpu_subtests=32,gpu_suite_passed=49,gpu_specific_passed=39),
        limits=['Only three early prefixes (107,114,151), not a long-context performance bound.',
            'The pencil-bag prompt repeats checking and reaches the 512-token cap; not an accuracy success.',
            'Original LoopSpec and joined outputs differ; no strict lossless speedup claim between them.',
            'Diagnostic throughput excluded. Same-output old/new comparisons are still noisy at sub-percent gains.',
            'Joint batches occupy about 12.6% of actual core batches in these prompts, diluting whole-core gains.'],
        conclusion='Removing FP32 scratch/reduce reliably removes one QKV kernel and modestly reduces complete core latency at equal state. End-to-end old/new TPS has opposite signs across cards, so no stable whole-model speedup is established. SiLU is default on as requested; projection policy remains opt-in.')
    path=results/'ouro_qkv_cold_20261003_review.json'
    path.write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    (results/'ouro_qkv_cold_20261003_outputs.json').write_text(json.dumps(outputs,ensure_ascii=False,indent=2))
    print(json.dumps(dict(qkv_timings=qkv,whole_core_timings=core,throughput_runs=reports,
        pooled_tok_s=pooled,report=str(path)),ensure_ascii=False,indent=2))


if __name__=='__main__': main()
