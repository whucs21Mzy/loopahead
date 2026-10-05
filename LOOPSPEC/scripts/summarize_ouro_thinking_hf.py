"""Reconstruct Thinking boundaries from saved HF IDs; never initialize CUDA.

Original records are preserved, including older skip-special-token displays.
This repair is reporting-only: it cannot change model outputs or claim parity.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sglang_recurrent.modeling.ouro_chat import decode_ouro_output, ouro_metadata
from benchmark_chat_exploration import write_json
from raven_chat_quality import answer_quality


def reconcile(root):
    from transformers import AutoTokenizer
    root = Path(root)
    audit = json.loads((root / 'audit.json').read_text())
    _, thinking = ouro_metadata(audit['model'])
    tokenizer = AutoTokenizer.from_pretrained(audit['model'], local_files_only=True, trust_remote_code=True)
    records = json.loads((root / 'requests.json').read_text())
    parsed = []
    for row in records:
        cases = json.loads(Path(row['manifest']).read_text())
        case = next(c for c in cases if c['prompt_id'] == row['prompt_id'])
        if row['prompt_token_ids'] != case['input_ids']:
            raise ValueError('HF saved input differs from the official manifest')
        decoded = decode_ouro_output(tokenizer, row['output_ids'], entered_thinking=thinking)
        expected = case.get('expected')
        quality = answer_quality(decoded['thinking']['answer'] or '', expected) if expected is not None else dict(answer_status='not_scored')
        parsed.append(dict(row, **decoded, quality=quality,
            reporting_only_reconstructed_from_saved_ids=True))
    write_json(root / 'parsed_requests.json', parsed)
    (root / 'parsed_outputs.txt').write_text('\n\n'.join(
        f'===== {r["name"]} | {r["finish_reason"]} =====\n{r["raw_text"]}' for r in parsed))
    summary = dict(model=audit['model'], steps=audit['steps'],
        cache_prefix_checks=audit.get('cache_prefix_checks', 0),
        cache_prefix_top1_mismatches=audit.get('cache_prefix_top1_mismatches', 0),
        outputs=[dict(prompt_id=r['prompt_id'], name=r['name'], tokens=len(r['output_ids']),
            reasoning_closed=r['thinking']['reasoning_closed'], quality=r['quality']) for r in parsed])
    comparison = root / 'serving_comparison.json'
    if comparison.exists():
        summary['serving_comparison'] = json.loads(comparison.read_text())
    write_json(root / 'parsed_summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(reconcile(args.root), ensure_ascii=False, indent=2))
