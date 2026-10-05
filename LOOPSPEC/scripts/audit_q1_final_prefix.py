"""Offline audit of archived controlled q1 FINAL-prefix experiments.

Checks the archived serving revision, not a possibly newer working tree.
Reports actual core batches, exact IDs, canonical commit groups and ownership.
Does not run a GPU or treat local tree acceptance as saved cycles.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile

from audit_raven_long_repair import check_ownership
from benchmark_raven_long_repair import quality


def verify_archive(root, manifest):
    archive = root / 'source.tar.gz'
    if hashlib.sha256(archive.read_bytes()).hexdigest() != manifest['source_archive_sha256']:
        raise ValueError('archive checksum mismatch')
    digest = hashlib.sha256()
    with tarfile.open(archive, 'r:gz') as stream:
        for member in sorted((m for m in stream.getmembers() if m.isfile()), key=lambda m: m.name):
            data = stream.extractfile(member).read()
            digest.update(member.name.encode() + b'\0' + str(len(data)).encode() + b'\0' + data)
    if digest.hexdigest() != manifest['strict_source_digest']:
        raise ValueError('archived source digest mismatch')


def audit(root):
    if not __debug__:
        raise RuntimeError('audit assertions require Python without -O')
    root = Path(root).resolve()
    manifest = json.loads((root / 'manifest.json').read_text())
    verify_archive(root, manifest)
    assert json.loads((root / 'complete.json').read_text())['completed']
    prompts = json.loads((root / 'raven_prompts.json').read_text())
    reference, results = {}, []
    for spec in manifest['specs']:
        rows = json.loads((root / (spec['name'] + '_outputs.json')).read_text())
        totals, rounds, cases, fixed = Counter(), {}, {}, []
        diagnostic = spec['env']['LOOPSPEC_RAVEN_Q1_FINAL_PREFIX_CHECK'] == '1'
        assert len(rows) == len(prompts) * (1 if diagnostic else manifest['rounds'])
        for row in rows:
            m = row['metrics']
            key = row['round'], row['prompt_id']
            assert row['request_id'] == m['request_id']
            assert m['decode_tokens'] == len(row['output_ids']) - 1
            assert row['prompt_token_ids'] == prompts[row['prompt_id']]['input_ids']
            if spec['arm'] == 'loopspec':
                reference[key] = row
            elif not diagnostic:
                assert row['prompt_token_ids'] == reference[key]['prompt_token_ids']
                assert row['output_ids'] == reference[key]['output_ids']
            check_ownership(m, fusion=spec['arm'] == 'fusion', anchored=False)
            if spec['env']['LOOPSPEC_RAVEN_Q1_FINAL_PREFIX_CAPTURE'] == '1':
                assert m['q1_final_prefix_published_generated_inputs'] == m['decode_tokens']
                assert m['q1_final_prefix_published_length'] == len(row['prompt_token_ids']) + m['decode_tokens']
                assert m['q1_final_prefix_committed_q1_compared'] == m['committed_q1_compared']
                assert m['q1_final_prefix_committed_q1_matched'] == m['committed_q1_matched']
            guard = quality(row['output_ids'], eos_ids=prompts[row['prompt_id']]['eos_token_ids'])
            assert guard['repetition_eligible']
            if row['finish_reason']['type'] == 'stop':
                assert row['output_ids'][-1] in prompts[row['prompt_id']]['eos_token_ids']
            if diagnostic:
                records = json.loads(m.get('q1_final_prefix_check_records', '[]'))
                assert records and all(r['finite'] and all(r['unchanged'].values()) for r in records)
                fixed.extend(records)
            totals.update({k: v for k, v in m.items() if isinstance(v, (int, float))})
            round_totals = rounds.setdefault(row['round'], Counter())
            round_totals.update({k: v for k, v in m.items() if isinstance(v, (int, float))})
            case = cases.setdefault(row['prompt_id'], Counter())
            case.update({k: v for k, v in m.items() if isinstance(v, (int, float))})
        def rate(counts):
            return counts['decode_tokens'] / counts['decode_seconds']
        def work(counts):
            return dict(cycles=counts['pipeline_cycles'],
                core_batches=counts['ordinary_core_model_batches'] + 8 * counts['q1_total_forward_passes']
                    - counts['joint_core_model_batches_saved'],
                grouped_extra_submits=counts['q1_tree_continuous_grouped_extra_tokens'],
                empty_cycles=counts['q1_tree_continuous_no_commit_cycles'])
        compared = totals['committed_q1_compared']
        results.append(dict(name=spec['name'], diagnostic=diagnostic, tok_s=rate(totals), **work(totals),
            decode_tokens=totals['decode_tokens'], final_q1_match=totals['committed_q1_matched'] / compared,
            tree_calls=totals['q1_tree_calls'],
            local_mean_accepted=totals['q1_tree_accepted'] / totals['q1_tree_calls'] if totals['q1_tree_calls'] else None,
            tree_final_nonroot_nodes=totals['q1_tree_survival_final_nonroot_nodes'],
            round_tok_s={str(k): rate(v) for k, v in rounds.items()},
            per_prompt=[dict(prompt_id=k, name=prompts[k]['name'], tok_s=rate(v), **work(v)) for k, v in cases.items()],
            fixed_state_checks=fixed))
    return dict(archived_source_integrity=True, ownership_closed=True, publication_closed=True,
        full_ids_equal=bool(reference), results=results, limitations=[
            'Four prompt contexts; repeated rounds measure timing, not independent answer-quality samples.',
            'Native reference is kernel-matched LoopSpec, not independent HF or unmodified SGLang.',
            'Arithmetic outputs in this native reference are wrong; throughput equality is not answer accuracy.',
            'Tree final-nonroot counters are cohort attribution; canonical grouped-extra submits close the cycle ledger.',
            'Fixed-state diagnostic runs include synchronization and are excluded from throughput comparisons.',
        ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.root)
    (args.root / 'verified_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'results'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
