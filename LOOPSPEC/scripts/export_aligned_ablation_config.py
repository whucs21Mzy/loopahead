"""Export matched T0 ablation arms for an existing server-local runner.

CPU-only, no GPU discovery, model loading or job launch. Read one fusion
spec (or a runner status JSON with a spec field), then export three isolated
contrasts with an identical full-fusion control. This avoids depending on
guava's unpublished result directories or hard-coded queue GPU assignments.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from benchmark_block_pipeline_ablation import ablation_arms as block_arms
from benchmark_ngram_ablation import ablation_arms as ngram_arms
from benchmark_q1_update_timing_ablation import ablation_arms as q1_arms


def aligned_arms(fusion, *, ledger=True):
    """Use existing treatment builders, not a second inference implementation."""
    q1 = q1_arms(fusion, ledger=ledger)
    full = json.loads(json.dumps(q1[-1]))
    result = dict(block=block_arms(full), ngram=ngram_arms(full), q1=q1)
    controls = [result['block'][0], result['ngram'][0], result['q1'][-1]]
    normalized = [{k: v for k, v in arm.items() if k != 'name'} for arm in controls]
    if any(arm != normalized[0] for arm in normalized[1:]):
        raise ValueError('The three experiments must share the same full-fusion control')
    return result


def input_identity(path):
    """Hash exact pretokenized inputs. Never re-render, clip or resample them."""
    path = Path(path)
    data = path.read_bytes()
    cases = json.loads(data)
    if not isinstance(cases, list) or not cases:
        raise ValueError('Inputs must be a nonempty pretokenized prompt manifest')
    identities = []
    for case in cases:
        pid = case.get('prompt_id') if isinstance(case, dict) else None
        if type(pid) is not int or pid < 0:
            raise ValueError('Each input requires a nonnegative integer prompt_id')
        for key in ('input_ids', 'eos_token_ids'):
            value = case.get(key)
            if not isinstance(value, list) or not value or any(
                    type(token) is not int or token < 0 for token in value):
                raise ValueError(f'Each input requires nonempty integer {key}')
        identities.append(pid)
    if identities != list(range(len(cases))):
        raise ValueError('Prompt IDs must remain complete, ordered and contiguous from zero')
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(data).hexdigest(),
        requests=len(cases), prompt_ids=identities,
        protocol='Replay input_ids, per-request EOS and stop strings unchanged')


def export_config(spec_path, output, *, ledger=True, model_path=None,
                  cost_profile=None, inputs=None):
    spec_path, output = Path(spec_path), Path(output)
    if output.exists():
        raise FileExistsError(f'Refuse to overwrite an existing configuration: {output}')
    raw = spec_path.read_bytes()
    document = json.loads(raw)
    if not isinstance(document, dict):
        raise ValueError('Fusion spec must be a JSON object')
    fusion = json.loads(json.dumps(document.get('spec', document)))
    if not isinstance(fusion, dict):
        raise ValueError('Fusion spec must be a JSON object')
    if model_path is not None:
        fusion['model_path'] = str(Path(model_path).resolve())
    if cost_profile is not None:
        if not isinstance(fusion.get('env'), dict):
            raise ValueError('Fusion spec must contain its complete env object')
        # This is a path relocation, not device validation or recalibration.
        fusion['env']['LOOPSPEC_RAVEN_TREE_COST_PROFILE'] = str(Path(cost_profile).resolve())
    arms = aligned_arms(fusion, ledger=ledger)
    identity = input_identity(inputs) if inputs is not None else None
    result = dict(schema='echo_loopspec_aligned_ablation_v1', temperature=0,
        normal_eos_required=True, timing_ledger_enabled=ledger, experiments=arms,
        source_spec_sha256=hashlib.sha256(raw).hexdigest(), inputs=identity,
        execution='Configuration export only. Use the server-local runner, with fresh '
            'same-GPU arms and the same inputs for every experiment. No job was launched.',
        cost_profile_note='Changing a cost-profile path does not make a different-device '
            'profile valid. Calibrate on the target GPU or choose one common cost policy '
            'before exporting, then keep it fixed in every arm.',
        contrasts=dict(block='block_pipeline_on / block_pipeline_off',
            ngram='ngram_history_on / ngram_history_off',
            q1_content='committed_q1 / history_only',
            q1_timing='early_q1 / committed_q1'))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fusion-spec', type=Path, required=True,
        help='Complete fusion-arm JSON, or status.json containing its spec')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--inputs', type=Path,
        help='Optional exact pretokenized prompt manifest to hash and validate')
    parser.add_argument('--model-path', type=Path,
        help='Relocate the checkpoint path identically in all arms')
    parser.add_argument('--cost-profile', type=Path,
        help='Relocate an already validated target-device cost profile, without recalibration')
    parser.add_argument('--timing-ledger', choices=('on', 'off'), default='on')
    args = parser.parse_args()
    exported = export_config(args.fusion_spec, args.output,
        ledger=args.timing_ledger == 'on', model_path=args.model_path,
        cost_profile=args.cost_profile, inputs=args.inputs)
    print(json.dumps(dict(output=str(args.output.resolve()),
        experiments={name: [arm['name'] for arm in arms]
            for name, arms in exported['experiments'].items()},
        timing_ledger_enabled=exported['timing_ledger_enabled'], launched=False)))


if __name__ == '__main__':
    main()
