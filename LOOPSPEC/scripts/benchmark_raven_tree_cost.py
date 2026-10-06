"""Model-specific measured q1-core admission, same S/K and draft budget.

Diagnostic paired tree/root costs are NEVER TPS results. Production audit
and net controls load a frozen profile matching model/schedule/GPU/kernels.
No arbitrary kernel/window or target-stage changes; FINAL still authorizes.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from benchmark_raven_final_work import main as run_final, specs as base_specs
from benchmark_raven_repair_ablation import finalize
from raven_best_preset import PRESET


def specs(model, *, preset=PRESET, context_length=None, minimum=4,
          profile=None, diagnostic=None):
    choices = base_specs(model, preset=preset, context_length=context_length, minimum=minimum)
    base = next(s for s in choices if s['name'] == 'fusion_off')
    baseline = next(s for s in choices if s['name'] == 'loopspec_kernels')
    def variant(name, **env):
        return dict(base, name=name, env={**base['env'], **env})
    if diagnostic is not None:
        return [baseline, variant('fusion_cost_diagnostic',
            LOOPSPEC_RAVEN_TREE_COST_DIR=str(Path(diagnostic).resolve()),
            LOOPSPEC_RAVEN_TREE_COST_LIMIT='64', LOOPSPEC_RAVEN_TREE_COST_REPEATS='3')]
    if profile is None:
        raise ValueError('provide a separately measured profile')
    common = dict(LOOPSPEC_RAVEN_TREE_COST_PROFILE=str(Path(profile).resolve()))
    return [baseline, variant('fusion_reference'),
        variant('fusion_cost_audit', **common, LOOPSPEC_RAVEN_TREE_COST_ADMISSION='audit'),
        variant('fusion_cost_net', **common, LOOPSPEC_RAVEN_TREE_COST_ADMISSION='net'),
        variant('fusion_reference_repeat')]


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--cost-profile', type=Path)
    parser.add_argument('--cost-diagnostic', action='store_true')
    local, remaining = parser.parse_known_args()
    if local.cost_diagnostic == bool(local.cost_profile):
        parser.error('choose exactly one of --cost-diagnostic/--cost-profile')
    frozen_profile = local.cost_profile.read_bytes() if local.cost_profile else None
    sys.argv = [sys.argv[0], '--root', str(local.root), *remaining]
    def builder(model, **kwargs):
        if local.cost_profile and local.cost_profile.read_bytes() != frozen_profile:
            raise RuntimeError('cost profile changed during benchmark')
        return specs(model, profile=local.cost_profile,
            diagnostic=local.root / 'cost_probe' if local.cost_diagnostic else None, **kwargs)
    try:
        run_final(spec_builder=builder, scope=__doc__)
    finally:
        if (local.root / 'summary.json').exists():
            if local.cost_diagnostic:
                rows = json.loads((local.root / 'summary.json').read_text())
                for row in rows:
                    if row['name'].startswith('fusion_'):
                        row.update(diagnostic_only=True, timing_eligible=False, tok_s=None)
                        for field in ('validated_output',):
                            if field in row: row[field]['tok_s'] = None
                (local.root / 'summary.json').write_text(json.dumps(rows, indent=2))
            else:
                if local.cost_profile.read_bytes() != frozen_profile:
                    raise RuntimeError('cost profile changed during benchmark')
                finalize(local.root)
                profile = json.loads(frozen_profile)
                (local.root / 'frozen_cost_profile.json').write_text(json.dumps(profile, indent=2))
                manifest_path = local.root / 'manifest.json'
                manifest = json.loads(manifest_path.read_text())
                manifest['cost_profile_sha256'] = hashlib.sha256(frozen_profile).hexdigest()
                manifest_path.write_text(json.dumps(manifest, indent=2))
                comparisons = json.loads((local.root / 'repair_comparison.json').read_text())
                for row in comparisons['comparisons']:
                    records = json.loads((local.root / (row['name'] + '_outputs.json')).read_text())
                    counts = Counter()
                    for record in records:
                        counts.update({key: value for key, value in record['metrics'].items()
                            if key.startswith('q1_tree_cost_') and isinstance(value, (int, float))})
                    row['tree_cost_admission'] = dict(counts)
                (local.root / 'cost_comparison.json').write_text(json.dumps(comparisons, indent=2))


if __name__ == '__main__':
    main()
