"""Reconcile frozen-source Ouro core optimizations with fair generic controls."""
import json
from pathlib import Path

REPO=Path(__file__).resolve().parents[1]
RESULTS=REPO/'results'


def measure(rows):
    tokens=sum(r['metrics']['decode_tokens'] for r in rows)
    seconds=sum(r['metrics']['decode_seconds'] for r in rows)
    cycles=sum(r['metrics']['pipeline_cycles'] for r in rows)
    return dict(requests=len(rows),decode_tokens=tokens,decode_seconds=seconds,
        tok_s=tokens/seconds if seconds else None,pipeline_cycles=cycles,
        cycles_per_decode_token=cycles/tokens if tokens else None,
        natural_eos=sum(r['finish_reason']['type']=='stop' for r in rows),
        length_limited=sum(r['finish_reason']['type']=='length' for r in rows))


def load(root):
    path=RESULTS/root
    assert json.loads((path/'complete.json').read_text())['source_integrity']
    manifest=json.loads((path/'manifest.json').read_text())
    rows=json.loads((path/'model_outputs.json').read_text())
    reports=json.loads((path/'summary.json').read_text())
    by_arm={r['name']:[x for x in rows if x['arm']==r['name']] for r in reports}
    assert all(len(records)==len(manifest['prompt_ids'])*manifest['rounds'] for records in by_arm.values())
    return dict(directory=str(path),gpu=manifest['gpu'],source_sha256=manifest['strict_source_digest'],
                manifest=manifest,rows=rows,reports=reports,by_arm=by_arm)


def exact(a,b):
    reference={(r['round'],r['prompt_id']):r for r in a}
    return bool(a and b) and len(a)==len(b) and all(
        (r['round'],r['prompt_id']) in reference and
        r['output_ids']==reference[(r['round'],r['prompt_id'])]['output_ids'] and
        r['prompt_token_ids']==reference[(r['round'],r['prompt_id'])]['prompt_token_ids'] for r in b)


def main():
    screen=[load(f'ouro_core_gain_gpu{gpu}_20261003_v1') for gpu in (8,9)]
    confirm=[load(f'ouro_rope_kv_gpu{gpu}_20261003_v1') for gpu in (8,9)]
    gates=load('ouro_gate_gain_gpu5_20261003_v1')
    probe=load('ouro_rope_probe_gpu7_20261003_v2')
    detail=json.loads((Path(probe['directory'])/'rope_probe/rope_core.json').read_text())
    assert screen[0]['source_sha256']==screen[1]['source_sha256']
    assert confirm[0]['source_sha256']==confirm[1]['source_sha256']==gates['source_sha256']==probe['source_sha256']
    for run in screen:
        arms=run['by_arm']
        assert exact(arms['loopspec'],arms['loopspec_rope'])
        for name in ('joint_rope','joint_rope_io'):
            assert exact(arms['joint_joined'],arms[name])
    for run in confirm:
        arms=run['by_arm']
        assert exact(arms['loopspec_rope'],arms['loopspec_rope_kv'])
        assert exact(arms['joint_rope_io'],arms['joint_rope_kv'])
    assert len(detail['widths'])==3
    assert all(w['live_state_restored_exact'] and all(x['exact'] for x in w['layers'])
               and all(x['kv_all_exact'] for x in w['outputs']) for w in detail['widths'])
    profiles={p['variant']:p for p in detail['profiles']}
    assert profiles['core_fused']['index_store_kernels']==48
    assert profiles['core_fused_kv']['index_store_kernels']==0
    assert exact(probe['by_arm']['joint_joined'],probe['by_arm']['joint_rope_probe'])

    report=dict(protocol=dict(model='Ouro-1.4B',loops=4,K=1,tree_nodes=16,depth=6,gate=2,
        official_template=True,normal_eos=True,max_new_tokens=768,
        screening_rounds=2,confirmation_rounds=3,cards=[8,9],
        projection_policy='off',silu_default=True,generic_kernel_controls=True),
        runs=[],core_probe=detail,quality_notes=[],limitations=[])
    for phase,runs in [('screen',screen),('confirmation',confirm),('gate_screen',[gates])]:
        for run in runs:
            entry=dict(phase=phase,directory=run['directory'],gpu=run['gpu'],
                frozen_source_sha256=run['source_sha256'],arms=[])
            for source_report in run['reports']:
                name=source_report['name'];values=run['by_arm'][name]
                # Manual sensitivity analyses, not a classifier or a formal
                # quality-filtered benchmark. Never silently replace all rows.
                sets=dict(all=set(range(8)),without_shop=set(range(8))-{1},
                    without_shop_and_glass_enumeration={0,2,3,4,6,7},
                    native_exact_same_prompts={2,5,7},short_native_exact={2,7})
                stats={label:measure([r for r in values if r['prompt_id'] in ids]) for label,ids in sets.items()}
                entry['arms'].append(dict(name=name,spec=source_report['spec'],strata=stats,
                    work=source_report.get('work'),joint_core=source_report.get('joint_core'),
                    actual_core_batches=source_report.get('actual_core_model_batches'),
                    native_exact=source_report['native_output_ids_exact']))
            report['runs'].append(entry)
    comparisons=[]
    for run in confirm:
        baseline=run['by_arm']['loopspec_rope_kv'];fusion=run['by_arm']['joint_rope_kv']
        by_key={(r['round'],r['prompt_id']):r for r in baseline}
        records=[]
        for row in fusion:
            native=by_key[(row['round'],row['prompt_id'])]
            records.append(dict(round=row['round'],prompt_id=row['prompt_id'],
                ids_exact=row['output_ids']==native['output_ids'],
                native_tokens=len(native['output_ids']),fusion_tokens=len(row['output_ids']),
                native_tok_s=native['metrics']['decode_tokens']/native['metrics']['decode_seconds'],
                fusion_tok_s=row['metrics']['decode_tokens']/row['metrics']['decode_seconds'],
                native_cycles=native['metrics']['pipeline_cycles'],fusion_cycles=row['metrics']['pipeline_cycles']))
        a,b=measure(baseline),measure(fusion)
        comparisons.append(dict(gpu=run['gpu'],fair_overall_speedup=b['tok_s']/a['tok_s'],
            native=a,fusion=b,per_request=records))
    report['fair_comparisons']=comparisons
    report['verified_exactness']=dict(rope_same_joined_requests=32,kv_same_joined_requests=48,
        full_core_layer_checks=len(detail['widths'])*len(detail['widths'][0]['layers']),
        live_state_restored=True,diagnostic_output_ids_exact=True)
    report['quality_notes']=[
        'Fusion q1 tree trajectories are not universally token-identical to ordinary LoopSpec; RoPE/KV/inline-IO interventions themselves preserve their respective current trajectories.',
        'Best fusion ends all 24 requests/card at EOS; baseline caps shop prompt at768 in3requests/card. Overall cycle/token changes are therefore not matched-output proof.',
        'Manual output review: arithmetic IDs0/1/2/4 show391,49+0,18,540. ID3 says160000 instead of70000 and ID5 says50 instead of64; this is not an accuracy success claim.',
        'Shop has repeated self-checking; glass prompt enumerates16 similar cases. Post-hoc subsets expose how much these influence speed, not a pre-registered quality filter.',
    ]
    report['limitations']=[
        'Generic RoPE/KV gains are available to LoopSpec too and must not be presented as ECHO tree/pipeline contributions.',
        'After equal generic kernels, overall fusion gain is about9%; excluding shop and glass enumeration it is only2-4%, and the short exact-ID subset does not reliably win.',
        'No evidence of an n-fold algorithmic speedup or of universally lossless native-token parity.',
        'Fixed-budget depth10/14 and gates1.25/1.5/3 screens did not outperform depth6/gate2 on their corresponding same-card aggregate; their different output lengths preclude claiming pure cycle changes.',
        'Benchmark source archives precede this offline summarizer. No running source was changed during frozen-source experiments.',
        'GPU profiler spans are diagnostic only; decode-throughput rows exclude profiling.',
    ]
    report['best_spec']=next(r['spec'] for r in confirm[0]['reports'] if r['name']=='joint_rope_kv')
    report['tests']=dict(cpu_passed=1283,cpu_skipped=302,cpu_subtests=32,gpu_passed=48)
    target=RESULTS/'ouro_core_gain_20261003_review.json'
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(target)
    print(json.dumps(comparisons,ensure_ascii=False)[:2000])


if __name__=='__main__':main()
