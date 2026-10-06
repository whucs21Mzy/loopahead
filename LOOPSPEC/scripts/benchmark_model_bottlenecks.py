"""Separate repair/ancestor/cache/K-coverage ablations at frozen best budgets.

No shortened targets, independent bonus forwards, tree-budget expansion or
EOS suppression. Every arm saves all IDs and text. Candidate output drift is
reported, never silently excluded. Unknown measured costs remain fail-open.
"""
import argparse
import json
from pathlib import Path
import sys

from benchmark_ouro_family import main as run_ouro
from benchmark_ouro_base_operators import specs as base_ouro_specs
from benchmark_ouro_thinking_core import specs as thinking_specs, finalize as ouro_finalize
from benchmark_raven_final_work import main as run_raven, specs as raven_specs
from benchmark_raven_repair_ablation import finalize as raven_finalize
from benchmark_raven_tree_cost import specs as cost_specs


def cache_env(family):
    prefix = 'LOOPSPEC_' + family.upper() + '_Q1_STATE_'
    return {prefix + 'REUSE': 'reuse', prefix + 'SCOPE': 'tree_heads',
            prefix + 'CAPACITY': '4', prefix + 'PER_TREE': '1'}


def specs(model, *, track, cost_profile=None, cost_diagnostic=None, **kwargs):
    if track in ('base', 'thinking'):
        choices = (base_ouro_specs if track == 'base' else thinking_specs)(model, **kwargs)
        best = ('fusion_norm_both' if track == 'thinking' and '1.4B' in str(model)
                else 'fusion_norm_qkv64_narrow')
        base = next(s for s in choices if s['name'] == best)
        native = next(s for s in choices if s['name'] == 'loopspec_kernels')
        # Compare algorithms under identical numeric operators.
        operators = {k:v for k,v in base['env'].items() if k.startswith((
            'LOOPSPEC_OURO_NORM_', 'LOOPSPEC_OURO_PROJECTION_'))}
        native = dict(native, env={**native['env'], **operators})
    elif track == 'olmo':
        choices = cost_specs(model, profile=cost_profile, diagnostic=cost_diagnostic, **kwargs)
        # Cost identity includes captured K widths. Diagnostic and serving
        # use the SAME extension; no transplant of an old kernel cost table.
        extra = '17,18,19,20,21,23,25,26,27,28,31,32'
        for choice in choices:
            # Native LoopSpec has a smaller role arena and never runs causal
            # wide rows. Do not request fusion-only widths from that control.
            choice['env'] = {**choice['env'],
                'LOOPSPEC_RAVEN_ORDINARY_K_EXTRA_WIDTHS': extra if choice['arm'] == 'fusion' else ''}
        if cost_diagnostic is None:
            reference = next(s for s in choices if s['name'] == 'fusion_reference')
            choices.insert(1, dict(reference, name='fusion_k16', env={**reference['env'],
                'LOOPSPEC_RAVEN_ORDINARY_K_EXTRA_WIDTHS': ''}))
            net = next(s for s in choices if s['name'] == 'fusion_cost_net')
            choices.insert(-1, dict(net, name='fusion_cost_wavefront', env={**net['env'],
                'LOOPSPEC_RAVEN_TREE_COST_REWARD': 'wavefront'}))
        return choices
    else:
        choices = raven_specs(model, **kwargs)
        base = next(s for s in choices if s['name'] == 'fusion_off')
        native = next(s for s in choices if s['name'] == 'loopspec_kernels')
    base = dict(base, name='fusion_reference')
    def variant(name, **env):
        return dict(base, name=name, env={**base['env'], **env})
    if track == 'huginn':
        variants = [
            variant('fusion_repair_tile8', LOOPSPEC_RAVEN_REPAIR_ACTIVE_ROWS='8'),
            variant('fusion_repair_tile12', LOOPSPEC_RAVEN_REPAIR_ACTIVE_ROWS='12'),
            variant('fusion_repair_frontier2', LOOPSPEC_RAVEN_REPAIR_FRONTIER_WINDOW='2'),
            variant('fusion_repair_survival05', LOOPSPEC_RAVEN_REPAIR_MIN_SURVIVAL='0.05'),
            variant('fusion_repair_selective', LOOPSPEC_RAVEN_REPAIR_FRONTIER_WINDOW='2',
                    LOOPSPEC_RAVEN_REPAIR_MIN_SURVIVAL='0.05')]
    elif track == 'thinking':
        ancestry = dict(LOOPSPEC_Q1_TREE_ANCESTOR_GATE='q2_consistent')
        variants = [variant('fusion_ancestor', **ancestry),
                    variant('fusion_park_direct', LOOPSPEC_OURO_CONFLICT_PARK='park_deep',
                        LOOPSPEC_OURO_CONFLICT_HOLD='until_final', LOOPSPEC_OURO_CONFLICT_DIRECT='1'),
                    variant('fusion_head_cache', **cache_env('ouro')),
                    variant('fusion_ancestor_cache', **ancestry, **cache_env('ouro'))]
    else:
        family = 'ouro' if track == 'base' else 'raven'
        retained = cache_env(family)
        variants = [variant('fusion_head_store', **{**retained,
            'LOOPSPEC_' + family.upper() + '_Q1_STATE_REUSE': 'store'}),
            variant('fusion_head_cache', **retained)]
        if track == 'base':
            variants.append(variant('fusion_park_direct', LOOPSPEC_OURO_CONFLICT_PARK='park_deep',
                LOOPSPEC_OURO_CONFLICT_HOLD='until_final', LOOPSPEC_OURO_CONFLICT_DIRECT='1'))
    return [native, base, *variants, variant('fusion_reference_repeat')]


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--track', required=True,
                        choices=('huginn', 'thinking', 'olmo', 'base', 'llama', 'tiny'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--cost-profile', type=Path)
    parser.add_argument('--cost-diagnostic', action='store_true')
    local, remaining = parser.parse_known_args()
    if local.track == 'olmo' and local.cost_diagnostic == bool(local.cost_profile):
        parser.error('OLMo needs exactly one of --cost-profile/--cost-diagnostic')
    if local.track != 'olmo' and (local.cost_profile or local.cost_diagnostic):
        parser.error('cost table is an OLMo-only control')
    sys.argv = [sys.argv[0], '--root', str(local.root), *remaining]
    if local.track not in ('base', 'thinking') and '--arms' not in remaining:
        defaults = {
            'huginn': 'loopspec_kernels,fusion_reference,fusion_repair_tile8,fusion_repair_tile12,'
                      'fusion_repair_frontier2,fusion_repair_survival05,fusion_repair_selective,fusion_reference_repeat',
            'llama': 'loopspec_kernels,fusion_reference,fusion_head_store,fusion_head_cache,fusion_reference_repeat',
            'tiny': 'loopspec_kernels,fusion_reference,fusion_head_store,fusion_head_cache,fusion_reference_repeat',
            'olmo': 'loopspec_kernels,fusion_cost_diagnostic' if local.cost_diagnostic else
                    'loopspec_kernels,fusion_k16,fusion_reference,fusion_cost_audit,fusion_cost_net,'
                    'fusion_cost_wavefront,fusion_reference_repeat'}
        sys.argv.extend(['--arms', defaults[local.track]])
    frozen = local.cost_profile.read_bytes() if local.cost_profile else None
    def builder(model, **kwargs):
        if local.cost_profile and local.cost_profile.read_bytes() != frozen:
            raise RuntimeError('cost profile changed during benchmark')
        return specs(model, track=local.track, cost_profile=local.cost_profile,
            cost_diagnostic=local.root / 'cost_probe' if local.cost_diagnostic else None, **kwargs)
    try:
        (run_ouro if local.track in ('base', 'thinking') else run_raven)(
            spec_builder=builder, scope=__doc__)
    finally:
        summary = local.root / 'summary.json'
        if summary.exists() and not local.cost_diagnostic:
            (ouro_finalize if local.track in ('base', 'thinking') else raven_finalize)(local.root)
        elif summary.exists():
            rows = json.loads(summary.read_text())
            for row in rows:
                if row.get('arm', 'fusion' if row['name'].startswith('fusion_') else '') == 'fusion':
                    row.update(diagnostic_only=True, timing_eligible=False, tok_s=None)
                    if 'validated_output' in row: row['validated_output']['tok_s'] = None
            summary.write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
