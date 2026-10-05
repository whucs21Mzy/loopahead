"""Audit forced-length IDs, immutable sources and actual KV/cache ownership."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import tarfile

REPO = Path(__file__).resolve().parents[1]


def check_ownership(m, *, fusion, anchored, step_size=8, repair_enabled=True):
    assert m['pipeline_cycles'] == (m['decode_tokens']
        - m['q1_tree_continuous_grouped_extra_tokens']
        + m['q1_tree_continuous_no_commit_cycles'])
    assert m['q1_tree_continuous_committed_positions'] == m['decode_tokens']
    assert m.get('q1_total_forward_passes', 0) == m.get('q1_tree_calls', 0)
    assert not m.get('q1_block_calls', 0) and not m.get('q1_tree_coverage_bonus_probe_calls', 0)
    if not fusion:
        return
    cache = lambda key: m.get('q1_sibling_cache_' + key, 0)
    assert cache('pending') == cache('pending_slots') == cache('unsettled_promotions') == 0
    assert cache('stored') == cache('reused') + sum(cache(k) for k in
        ('expired', 'closed', 'evicted', 'replaced'))
    assert cache('retained_slots') == cache('transferred_slots') + cache('released_slots')
    assert cache('reused') == cache('final_used') + cache('pruned_or_unconsumed')
    assert cache('avoided_q1_core_rows') == step_size * cache('reused')
    repair = (lambda key: m['ordinary_repair_' + key]) if repair_enabled else (
        lambda key: m.get('ordinary_repair_' + key, 0))
    assert repair('births') == repair('final_used') + repair('pruned_or_unconsumed')
    assert repair('early_active_peak') <= 4
    assert repair('early_resident_peak') <= 8
    assert repair('unsettled') == 0
    if not repair_enabled:
        assert not repair('births') and not repair('dormant_core_rows')
    if anchored:
        p = 'q1_tree_anchor_repair_survival_'
        assert m[p + 'unsettled'] == 0
        assert m[p + 'calls'] == sum(m[p + k] for k in
            ('complete', 'ancestor_lost', 'suffix_lost', 'censored'))
        assert m[p + 'calls'] == m['q1_tree_anchor_repair_launches']
        assert m['q1_tree_anchor_consumed'] == m['q1_tree_anchor_launches']


def main(argv=None):
    if not __debug__:
        raise RuntimeError('Audit assertions require Python without -O.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args(argv)
    ROOT = args.root.resolve()
    assert json.loads((ROOT / 'complete.json').read_text())['completed']
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    assert manifest['ignore_eos'] and not manifest['normal_eos']
    archive = ROOT / 'source.tar.gz'
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == manifest['archive_sha256']
    digest = hashlib.sha256()
    with tarfile.open(archive, 'r:gz') as stream:
        for member in sorted((m for m in stream.getmembers() if m.isfile()), key=lambda m: m.name):
            data = stream.extractfile(member).read()
            digest.update(member.name.encode() + b'\0' + str(len(data)).encode() + b'\0' + data)
    assert digest.hexdigest() == manifest['strict_source_digest']
    spec = importlib.util.spec_from_file_location('long_quality',
        REPO / 'scripts/benchmark_raven_long_repair.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    prompts = json.loads((ROOT / 'raven_prompts.json').read_text())
    rows = json.loads((ROOT / 'model_outputs.json').read_text())
    summaries = json.loads((ROOT / 'summary.json').read_text())
    specs = {s['name']: s['spec'] for s in summaries}
    reference = {(r['round'], r['prompt_id']): r for r in rows if r['arm'] == 'loopspec_kernels'}
    for row in rows:
        assert row['ignore_eos'] and row['finish_reason']['type'] == 'length'
        assert len(row['output_ids']) == manifest['length']
        assert row['metrics']['decode_tokens'] == manifest['length'] - 1
        assert row['request_id'] == row['metrics']['request_id']
        gold = reference[row['round'], row['prompt_id']]
        assert row['prompt_token_ids'] == gold['prompt_token_ids']
        assert row['output_ids'] == gold['output_ids']
        check = module.quality(row['output_ids'], eos_ids=prompts[row['prompt_id']]['eos_token_ids'])
        assert all(row['quality_check'][key] == value for key, value in check.items())
        check_ownership(row['metrics'], fusion=specs[row['arm']]['arm'] == 'fusion',
            anchored=specs[row['arm']]['env'].get('LOOPSPEC_Q1_TREE_COMPUTED_ANCHOR') == 'repair_early')
    comparisons = []
    for arm in summaries:
        valid = [r for r in rows if r['arm'] == arm['name'] and r['suite'] != 'probe'
                 and r['quality_check']['forced_screen_eligible']]
        baseline = [reference[r['round'], r['prompt_id']] for r in valid]
        total = lambda rs, key: sum(r['metrics'].get(key, 0) for r in rs)
        rate = lambda rs: total(rs, 'decode_tokens') / total(rs, 'decode_seconds') if rs else None
        work = lambda rs: dict(cycles=total(rs, 'pipeline_cycles'),
            core_batches=total(rs, 'ordinary_core_model_batches')
                + 8 * total(rs, 'q1_total_forward_passes') - total(rs, 'joint_core_model_batches_saved'),
            tree_calls=total(rs, 'q1_tree_calls'), accepted=total(rs, 'q1_tree_accepted'),
            extra_final=total(rs, 'q1_tree_continuous_grouped_extra_tokens'),
            empty_cycles=total(rs, 'q1_tree_continuous_no_commit_cycles'))
        comparisons.append(dict(arm=arm['name'], tok_s=rate(valid), **work(valid),
            same_request_native_tok_s=rate(baseline),
            speedup_vs_native=rate(valid) / rate(baseline) if valid else None,
            per_prompt=[dict(prompt_id=r['prompt_id'], name=r['prompt_name'],
                tok_s=rate([r]), **work([r]), quality=r['quality_check']) for r in valid]))
    report = dict(checked_requests=len(rows), full_ids_equal=True,
        ownership_and_source_integrity=True, normal_eos_benchmark_eligible=False,
        results=comparisons, limitations=[
            f'{manifest["rounds"]}-round fixed-length stress screen; exact IDs do not establish answer accuracy.',
            'Repetition guard is a heuristic; inspect full text before trusting quality.',
            'Ratios exclude the original short probe and any death-repetition request.',
            'Kernel-matched LoopSpec reference, not independent HF or unmodified SGLang.',
        ])
    (ROOT / 'verified_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
