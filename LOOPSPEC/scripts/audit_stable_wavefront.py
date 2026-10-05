"""Audit archived stable-wavefront output/KV ownership and matched timings."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from audit_q1_final_prefix import audit as audit_prefix, verify_archive
from audit_raven_long_repair import check_ownership


def audit(root, diagnostic_root=None):
    root = Path(root).resolve()
    report = audit_prefix(root)
    manifest = json.loads((root / 'manifest.json').read_text())
    records = {s['name']: json.loads((root / (s['name'] + '_outputs.json')).read_text())
               for s in manifest['specs']}
    control = {(r['round'], r['prompt_id']): r for r in records['stable_off']}
    results = {}
    workload = ('pipeline_cycles', 'ordinary_core_model_batches', 'joint_core_batches',
                'joint_core_model_batches_saved', 'q1_tree_calls', 'q1_tree_accepted',
                'q1_tree_reused_rows', 'q1_tree_survival_final_nonroot_nodes',
                'q1_tree_continuous_grouped_extra_tokens', 'q1_tree_continuous_no_commit_cycles')
    for name, rows in records.items():
        totals, rounds, cases = Counter(), {}, {}
        for r in rows:
            m = r['metrics']
            assert m.get('stable_wavefront_unconsumed', 0) == 0
            cycles = m.get('stable_wavefront_cycles', 0)
            assert cycles == m.get('stable_wavefront_consumed_posts', 0) == m.get('stable_wavefront_graph_launches_saved', 0)
            assert m.get('stable_wavefront_attempts', 0) == cycles + m.get('stable_wavefront_fallbacks', 0)
            if name == 'stable_graph':
                baseline = control[r['round'], r['prompt_id']]
                assert r['output_ids'] == baseline['output_ids']
                assert all(m[k] == baseline['metrics'][k] for k in workload)
            numeric = {k: v for k, v in m.items() if isinstance(v, (int, float))}
            totals.update(numeric)
            rounds.setdefault(r['round'], Counter()).update(numeric)
            cases.setdefault(r['prompt_id'], Counter()).update(numeric)
        def measurements(m):
            return dict(tok_s=m['decode_tokens'] / m['decode_seconds'],
                cycle_ms=1000 * m['decode_seconds'] / m['pipeline_cycles'],
                cycles=m['pipeline_cycles'],
                actual_core_batches=m['ordinary_core_model_batches'] + 8 * m['q1_total_forward_passes'] - m['joint_core_model_batches_saved'],
                grouped_extra_tokens=m['q1_tree_continuous_grouped_extra_tokens'],
                empty_cycles=m['q1_tree_continuous_no_commit_cycles'],
                graph_launches_saved=m['stable_wavefront_graph_launches_saved'],
                decision_host_ms=1000 * m['decision_read_host_seconds'],
                decision_sync_ms=1000 * m['decision_read_sync_wait_seconds'],
                decision_cpu_after_sync_ms=1000 * m['decision_read_cpu_after_sync_seconds'])
        results[name] = dict(**measurements(totals),
            round_measurements={k: measurements(v) for k, v in rounds.items()},
            per_prompt={k: measurements(v) for k, v in cases.items()},
            fast_cycle_coverage=totals['stable_wavefront_cycles'] / totals['pipeline_cycles'],
            fast_eligible_cycle_coverage=totals['stable_wavefront_cycles'] / totals['stable_wavefront_attempts']
                if totals['stable_wavefront_attempts'] else 0,
            stable_counters={k: v for k, v in totals.items() if k.startswith('stable_wavefront_')})
    report.update(stable_results=results, identical_model_work=True,
        fast_vs_control=results['stable_graph']['tok_s'] / results['stable_off']['tok_s'])
    # The archived serving revision counted prepared, over-width births as
    # "birth" rather than "width". Keep raw counters intact; the final source
    # fixes only this diagnostic categorization, not kernels or dispatch.
    report['limitations'].append('Archived fallback_birth also includes prepared births wider than eight rows; category order is fixed in current source.')
    if diagnostic_root is not None:
        diagnostic_root = Path(diagnostic_root).resolve()
        dmanifest = json.loads((diagnostic_root / 'manifest.json').read_text())
        verify_archive(diagnostic_root, dmanifest)
        assert json.loads((diagnostic_root / 'complete.json').read_text())['completed']
        drows = json.loads((diagnostic_root / 'stable_graph_diagnostic_outputs.json').read_text())
        assert len(drows) == 4
        checks = []
        for r in drows:
            check_ownership(r['metrics'], fusion=True, anchored=False)
            assert r['output_ids'] == control[r['round'], r['prompt_id']]['output_ids'][:len(r['output_ids'])]
            data = json.loads(r['metrics']['stable_wavefront_check_records'])
            assert data and all(d['finite'] and not any(d['errors'].values()) and all(d['unchanged'].values()) for d in data)
            checks.extend(data)
        report['fixed_state_validation'] = dict(archived_source_integrity=True, checkpoints=len(checks),
            all_logits_hidden_kv_mapping_ring_exact=True, full_ids_are_matched_prefix=True,
            setup_host_ms=mean(c['setup_host_ms'] for c in checks),
            ordinary_core_ms=mean(c['ordinary_core_gpu_ms'] for c in checks),
            ordinary_post_ms=mean(c['ordinary_post_gpu_ms'] for c in checks),
            ordinary_total_ms=mean(c['ordinary_total_gpu_ms'] for c in checks),
            stable_total_ms=mean(c['stable_total_gpu_ms'] for c in checks),
            excluded_from_throughput=True,
            timing_limit='One prepared replay per checkpoint, not a latency distribution or overlapped steady-state profile.')
    return report


def main():
    if not __debug__:
        raise RuntimeError('audit assertions require Python without -O')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--diagnostic-root', type=Path)
    args = parser.parse_args()
    report = audit(args.root, args.diagnostic_root)
    (args.root / 'verified_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('results', 'stable_results')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
