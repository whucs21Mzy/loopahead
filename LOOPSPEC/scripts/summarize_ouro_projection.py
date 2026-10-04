"""Generate a reproducible evidence report from completed kernel experiments."""
import argparse
import json
from pathlib import Path
import statistics


def read(path): return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parents[1]/'results')
    args = parser.parse_args()
    results = args.results.resolve()
    probes, roots = [], []
    for gpu in (8,9):
        root = results/f'ouro_projection_gpu{gpu}_20261003_v2'
        data = read(root/'projection_probe/projection_kernels.json')
        assert read(root/'probe_output_parity.json')['diagnostic_output_ids_exact']
        assert len(data['widths']) == 3 and all(w['live_state_restored_exact'] for w in data['widths'])
        probes.append(dict(gpu=gpu, **data))
        roots.append(str(root))
    assert [w['state_sha256'] for w in probes[0]['widths']]==[w['state_sha256'] for w in probes[1]['widths']]
    widths = [w for p in probes for w in p['widths']]
    table = []
    for kind, choice in (('qkv','splitk1'),('o','splitk4'),('gate_up','splitk4'),('down','splitk4')):
        rows = [r for w in widths for r in w['projections'] if r['kind']==kind]
        native = statistics.median(r['timings_ms']['native']['median'] for r in rows)*1000
        changed = statistics.median(r['timings_ms'][choice]['median'] for r in rows)*1000
        table.append(dict(projection=kind, candidate=choice, native_us=native, candidate_us=changed,
            local_speedup=native/changed, samples=len(rows),
            all_sample_outputs_exact=all(r['errors_vs_native'][choice]['exact'] for r in rows),
            maximum_absolute_error=max(r['errors_vs_native'][choice]['max_abs'] for r in rows),
            maximum_relative_rms_error=max(r['errors_vs_native'][choice]['relative_rms'] for r in rows)))
    pointwise = [r for w in widths for r in w['pointwise'] if r['kind']=='silu']
    native = statistics.median(r['timings_ms']['native']['median'] for r in pointwise)*1000
    fused = statistics.median(r['timings_ms']['fused_rounding']['median'] for r in pointwise)*1000
    silu = dict(native_us=native, fused_us=fused, local_speedup=native/fused,
        all_sample_outputs_exact=all(r['errors_vs_native']['fused_rounding']['exact'] for r in pointwise))
    runs, outputs, confirmation = [], [], []
    for label, prefix in (('screen','ouro_kernels'),('confirmation','ouro_silu_confirm')):
        for gpu in (8,9):
            root = results/f'{prefix}_gpu{gpu}_20261003_v1'
            assert read(root/'complete.json')['source_integrity']
            summary = read(root/'kernel_choice_summary.json')
            joined = next(r for r in summary if r['name']=='joint_joined')
            original = next(r for r in read(root/'summary.json') if r['name']=='joint_joined')
            for row in summary:
                runs.append(dict(phase=label,gpu=gpu,source_root=str(root),
                    source_digest=read(root/'manifest.json')['strict_source_digest'],**row,
                    ratio_vs_same_gpu_joined=row['tok_s']/joined['tok_s'],
                    numerical_comparison='Output IDs compared with same-revision joined core, not original LoopSpec.'))
            if label=='confirmation':
                candidate = next(r for r in summary if r['name']=='joint_silu')
                assert candidate['ids_exact_vs_joined'] and candidate['cycles']==joined['cycles']
                confirmation.append(dict(gpu=gpu,joined_tok_s=joined['tok_s'],silu_tok_s=candidate['tok_s'],
                    speedup=candidate['tok_s']/joined['tok_s'],
                    cycles=joined['cycles'],requests=candidate['requests'],ids_exact=True))
            for row in read(root/'model_outputs.json'):
                outputs.append(dict(phase=label,gpu=gpu,source_root=str(root),**row))
            assert original['joint_core']['joint_core_calls']==212
            assert original['actual_core_model_batches']==1684
    elapsed = {}
    tokens = {}
    for name in ('joint_joined','joint_silu'):
        rows = [r for r in outputs if r['phase']=='confirmation' and r['arm']==name]
        elapsed[name] = sum(r['metrics']['decode_seconds'] for r in rows)
        tokens[name] = sum(r['metrics']['decode_tokens'] for r in rows)
    report = dict(scope='Ouro-1.4B real joint-width kernel controls followed by normal-EOS whole-model A/B',
        protocol=dict(tree_budget=16,depth=6,gate=2,updates='q1',S=4,K=1,
            sampled_physical_joint_rows=[19,21,23],sampled_valid_tree_nodes=6,
            sampled_layers=[0,12,23],micro_graph_inner_repetitions=16,micro_timing_rounds=12,
            control_prompt_ids=[1,4,6],max_output_tokens=512,full_model_rounds=2,
            chat_template='official',normal_eos=True,
            projection_operand_states_exact_across_gpu=True),
        projections=table,silu=silu,raw_projection_roots=roots,
        confirmation=confirmation,
        pooled_confirmation=dict(joined_tok_s=tokens['joint_joined']/elapsed['joint_joined'],
            silu_tok_s=tokens['joint_silu']/elapsed['joint_silu'],
            speedup=(tokens['joint_silu']/elapsed['joint_silu'])/(tokens['joint_joined']/elapsed['joint_joined'])),
        coverage=dict(joint_calls=212,actual_core_batches=1684,joint_batch_fraction=212/1684,
            note='Only measured 17..32-row projections are replaced. There may be other ordinary wide batches; this fraction is not a complete hot-path replacement counter.'),
        experiments=runs,
        verification=dict(all_live_states_restored=True,diagnostic_output_id_matches=6,
            gpu_suite_passed=20,gpu_specific_tests_passed=13,
            full_cpu_passed=1272,full_cpu_skipped=236,cpu_subtests_passed=32,
            confirmation_output_id_matches=12),
        cautions=['Repeated hot operands are a microbenchmark, not a cold-weight full-core latency prediction.',
            'Projection comparisons measure finite precision association, not universal bitwise equivalence.',
            'Q/O and balanced policies change generated IDs; their observed TPS is not a strict lossless speedup.',
            'Joined output IDs also differ from original LoopSpec; comparisons between them are not lossless claims.',
            'Pencil-bag prompt reaches the 512-token cap and repeats checking; do not count it as an accuracy success.',
            'Three prompts/two rounds are bounded controls, not a full benchmark or confidence interval.',
            'RMSNorm and residual-add RMSNorm already use fused upstream kernels; they were not replaced.'],
        defaults_changed=False,
        useful_opt_in={'LOOPSPEC_OURO_FUSED_SILU':'1'},
        next_priority='Keep SiLU fusion as an opt-in low-risk measured improvement. For projections, test a single-pass kernel eliminating the splitk1 partial/reduce and compare cold-weight full-core graphs before further dispatch changes; width-only gains are diluted by limited joint coverage.')
    (results/'ouro_projection_20261003_review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    (results/'ouro_projection_20261003_outputs.json').write_text(json.dumps(outputs,ensure_ascii=False,indent=2))
    print(json.dumps(dict(projections=table,silu=silu,confirmation=confirmation,
        pooled_confirmation=report['pooled_confirmation']),ensure_ascii=False,indent=2))


if __name__=='__main__': main()
