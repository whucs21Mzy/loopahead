"""Transfer numerically guarded Thinking operators to base Ouro, not drafts.

Same selected eight-node tree, S4/K1/q2=2, official base template and normal
EOS in every fusion arm. Model-best selects cover for 1.4B, b2 for 2.6B.
Matched LoopSpec receives the same operators;
compare norm and QKV separately, retain all output IDs and restore probes.
"""
import argparse
from pathlib import Path
import sys

from benchmark_ouro_family import main as run_family, specs as family_specs
from benchmark_ouro_thinking_core import finalize
from sglang_recurrent.modeling.ouro_chat import ouro_metadata


def specs(model, *, context_length=4096, mem_fraction=.55, diagnostic=None,
          tree_policy='model-best'):
    config, thinking = ouro_metadata(model)
    if thinking or config['num_hidden_layers'] not in (24, 48):
        raise ValueError('select a released base 1.4B/2.6B Ouro checkpoint')
    if tree_policy not in ('model-best', 'cover', 'b2'):
        raise ValueError('select model-best/cover/b2 tree policy')
    selected_tree = ('cover' if config['num_hidden_layers'] == 24 else 'b2') \
        if tree_policy == 'model-best' else tree_policy
    previous = family_specs(model, context_length=context_length, mem_fraction=mem_fraction)
    original = next(s for s in previous if s['name'] == 'fusion8_d6_' + selected_tree)
    baseline = next(s for s in previous if s['name'] == 'loopspec_kernels')
    off = dict(LOOPSPEC_OURO_NORM_FUSION='off', LOOPSPEC_OURO_PROJECTION_KERNEL='off',
               LOOPSPEC_Q1_TREE_ROW_PRUNING='off')
    base = dict(original, name='fusion_reference', env={**original['env'], **off})
    baseline = dict(baseline, env={**baseline['env'], **off})
    norm = dict(LOOPSPEC_OURO_NORM_FUSION='both')
    qkv = dict(LOOPSPEC_OURO_PROJECTION_KERNEL='qkv', LOOPSPEC_OURO_PROJECTION_BLOCK_COLS='64',
               LOOPSPEC_OURO_PROJECTION_MIN_ROWS='1', LOOPSPEC_OURO_PROJECTION_MAX_ROWS='16')
    def variant(name, **env):
        return dict(base, name=name, env={**base['env'], **env})
    if diagnostic is not None:
        root, kind = diagnostic
        if kind not in ('norm', 'qkv'):
            raise ValueError('diagnostic kind must be norm/qkv')
        key = 'LOOPSPEC_OURO_NORM_CORE_PROBE_DIR' if kind == 'norm' else 'LOOPSPEC_OURO_THINKING_KERNEL_PROBE_DIR'
        return [baseline, variant('fusion_' + kind + '_diagnostic', **{key: str(Path(root).resolve())})]
    return [baseline,
        dict(baseline, name='loopspec_norm', env={**baseline['env'], **norm}),
        dict(baseline, name='loopspec_norm_qkv', env={**baseline['env'], **norm, **qkv}),
        base, variant('fusion_norm_both', **norm), variant('fusion_qkv64_narrow', **qkv),
        variant('fusion_norm_qkv64_narrow', **norm, **qkv), variant('fusion_reference_repeat')]


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--operator-diagnostic', choices=('norm', 'qkv'))
    parser.add_argument('--tree-policy', choices=('model-best', 'cover', 'b2'),
                        default='model-best', help='Only the control tree policy; operators never change it')
    local, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], '--root', str(local.root), *remaining]
    diagnostic = (local.root / (local.operator_diagnostic + '_probe'), local.operator_diagnostic) if local.operator_diagnostic else None
    builder = lambda model, **kwargs: specs(model, diagnostic=diagnostic,
        tree_policy=local.tree_policy, **kwargs)
    try:
        run_family(spec_builder=builder, scope=__doc__)
    finally:
        if (local.root / 'summary.json').exists():
            finalize(local.root, diagnostic=diagnostic is not None)


if __name__ == '__main__':
    main()
