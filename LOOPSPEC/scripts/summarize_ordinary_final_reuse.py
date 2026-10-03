"""Match the ordinary-only audit arms and report already-ready final windows."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    groups = {arm: json.loads((args.directory / arm / 'online16/requests.json').read_text())
              for arm in ('off', 'on')}
    reference = {(row['round'], row['prompt_id'], row['length']): row for row in groups['off']}
    result = {}
    for arm, rows in groups.items():
        result[arm] = {}
        for length in sorted({row['length'] for row in rows}):
            selected = [row for row in rows if row['length'] == length]
            def total(key):
                return sum(row['metrics'].get(key, 0) for row in selected)
            names = {key for row in selected for key in row['metrics']
                     if key.startswith('raven_ordinary_final_')}
            result[arm][length] = {
                'requests': len(selected),
                'exact_id_matches': sum(row['output_ids'] == reference[
                    row['round'], row['prompt_id'], row['length']]['output_ids'] for row in selected),
                'cycles': total('pipeline_cycles'),
                'tok_s': total('decode_tokens') / total('decode_seconds'),
                'core_rows': total('recurrent_rows'),
                'post_rows': total('post_rows'),
                'target_core_rows': total('raven_block_target_core_rows'),
                'block_calls': total('q1_block_calls'),
                'readback_wait_seconds': total('decision_read_sync_wait_seconds'),
                'readback_cpu_seconds': total('decision_read_cpu_after_sync_seconds'),
                **{name: total(name) for name in sorted(names)},
            }
    payload = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.write_text(payload)
    print(payload)


if __name__ == '__main__':
    main()
