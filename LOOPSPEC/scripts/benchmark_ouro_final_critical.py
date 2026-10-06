"""Thinking FINAL-critical successor controls, full S4 and the same tree budget.

Retains official reasoning template/EOS, joined graph core, causal wavefront,
q1 updates and all four recurrences. Operator improvements are shared with
fresh LoopSpec. Compare every output against the optimized fusion control.
Rows/cycles and FINAL-root waits are separate from speculative cache hits.
"""
import json
from pathlib import Path
import sys

from benchmark_ouro_family import main as run_family
from benchmark_ouro_thinking_core import specs as core_specs, finalize as core_finalize
from sglang_recurrent.modeling.ouro_chat import ouro_metadata


def specs(model, *, context_length=4096, mem_fraction=.55):
    choices = core_specs(model, context_length=context_length, mem_fraction=mem_fraction)
    config, _ = ouro_metadata(model)
    selected = ('fusion_norm_both' if config['num_hidden_layers'] == 24
                else 'fusion_norm_qkv64_narrow')
    previous = next(s for s in choices if s['name'] == selected)
    baseline = next(s for s in choices if s['name'] == 'loopspec_kernels')
    operators = {k:v for k, v in previous['env'].items()
                 if k.startswith('LOOPSPEC_OURO_NORM_') or k.startswith('LOOPSPEC_OURO_PROJECTION_')}
    loopspec = dict(baseline, env={**baseline['env'], **operators})
    base = dict(previous, name='fusion_reference', env={**previous['env'],
        'LOOPSPEC_OURO_FINAL_CRITICAL':'off',
        'LOOPSPEC_OURO_CONFLICT_PARK':'off',
        'LOOPSPEC_OURO_Q1_STATE_REUSE':'off'})
    audit = dict(LOOPSPEC_OURO_FINAL_CRITICAL='audit', LOOPSPEC_OURO_FINAL_CRITICAL_RECORDS='1')
    heads = dict(LOOPSPEC_OURO_Q1_STATE_SCOPE='tree_heads',
                 LOOPSPEC_OURO_Q1_STATE_CAPACITY='8')
    def variant(name, **env):
        return dict(base, name=name, env={**base['env'], **audit, **env})
    return [loopspec, base,
        variant('fusion_final_audit'),
        variant('fusion_final_progress', LOOPSPEC_OURO_FINAL_CRITICAL='progress'),
        variant('fusion_final_store', LOOPSPEC_OURO_Q1_STATE_REUSE='store',
                LOOPSPEC_OURO_Q1_STATE_CONSUMERS='final', **heads),
        variant('fusion_final_reuse', LOOPSPEC_OURO_Q1_STATE_REUSE='reuse',
                LOOPSPEC_OURO_Q1_STATE_CONSUMERS='final', **heads),
        variant('fusion_q2_final_reuse', LOOPSPEC_OURO_Q1_STATE_REUSE='reuse',
                LOOPSPEC_OURO_Q1_STATE_CONSUMERS='q2_final', **heads),
        variant('fusion_conflict_shadow', LOOPSPEC_OURO_CONFLICT_PARK='shadow',
                LOOPSPEC_OURO_CONFLICT_HOLD='until_final'),
        variant('fusion_conflict_park', LOOPSPEC_OURO_CONFLICT_PARK='park_deep',
                LOOPSPEC_OURO_CONFLICT_HOLD='until_final'),
        variant('fusion_conflict_births', LOOPSPEC_OURO_CONFLICT_PARK='park_deep',
                LOOPSPEC_OURO_CONFLICT_HOLD='until_final', LOOPSPEC_OURO_CONFLICT_BIRTHS='1'),
        variant('fusion_q2_reuse_park', LOOPSPEC_OURO_Q1_STATE_REUSE='reuse',
                LOOPSPEC_OURO_Q1_STATE_CONSUMERS='q2_final', **heads,
                LOOPSPEC_OURO_CONFLICT_PARK='park_deep',
                LOOPSPEC_OURO_CONFLICT_HOLD='until_final'),
        variant('fusion_q2_reuse_births', LOOPSPEC_OURO_Q1_STATE_REUSE='reuse',
                LOOPSPEC_OURO_Q1_STATE_CONSUMERS='q2_final', **heads,
                LOOPSPEC_OURO_CONFLICT_PARK='park_deep', LOOPSPEC_OURO_CONFLICT_HOLD='until_final',
                LOOPSPEC_OURO_CONFLICT_BIRTHS='1'),
        *[variant(name, LOOPSPEC_OURO_ROOT_REPAIR_ROWS=str(roots),
                  LOOPSPEC_OURO_Q1_STATE_REUSE=mode,
                  LOOPSPEC_OURO_Q1_STATE_SCOPE='tree_roots',
                  LOOPSPEC_OURO_Q1_STATE_CONSUMERS=consumers,
                  LOOPSPEC_OURO_Q1_STATE_CAPACITY='8')
          for name, roots, mode, consumers in (
            ('fusion_root1_store', 1, 'store', 'q2_final'),
            ('fusion_root1_final', 1, 'reuse', 'final'),
            ('fusion_root1_q2', 1, 'reuse', 'q2_final'),
            ('fusion_root2_q2', 2, 'reuse', 'q2_final'))]]


def finalize(root):
    core_finalize(root)
    rows = json.loads((root / 'core_comparison.json').read_text())
    for row in rows:
        requests = json.loads((root / (row['name'] + '_outputs.json')).read_text())
        for name, prefix in (('critical', 'ouro_final_critical_'), ('conflict', 'ordinary_conflict_')):
            numeric, hist = {}, {}
            for request in requests:
                for key, value in request['metrics'].items():
                    if not key.startswith(prefix):
                        continue
                    if isinstance(value, (int, float)):
                        numeric[key] = numeric.get(key, 0) + value
                    elif key.endswith('_histogram'):
                        for kind, count in value.items():
                            hist[kind] = hist.get(kind, 0) + count
            row[name] = numeric
            if hist:
                row[name + '_histogram'] = hist
    (root / 'critical_comparison.json').write_text(json.dumps(rows, indent=2))


def main():
    try:
        run_family(spec_builder=specs, scope=__doc__)
    finally:
        if '--root' in sys.argv:
            root = Path(sys.argv[sys.argv.index('--root') + 1])
            if (root / 'summary.json').exists():
                finalize(root)


if __name__ == '__main__':
    main()
