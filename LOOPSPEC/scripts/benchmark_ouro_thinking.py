"""Full-path Thinking screen: official reasoning, S4/K1, graphs and wavefront.

Each candidate preserves joined normal/tree core and causal ordinary remaining
loops. Admission and memory affect only proposals, never FINAL authorization.
An isolated target-block verifier, fresh bonus forwards and shorter target
recurrence are deliberately not used. All IDs and reasoning/answers are saved.
"""
import argparse
import json
from pathlib import Path
import sys

from benchmark_ouro_family import main as run_family, specs as family_specs
from sglang_recurrent.modeling.ouro_chat import ouro_metadata


def specs(model, *, context_length=4096, mem_fraction=.55):
    config, thinking = ouro_metadata(model)
    if not thinking or config['num_hidden_layers'] not in (24, 48):
        raise ValueError('select a released 1.4B/2.6B Ouro Thinking checkpoint')
    previous = family_specs(model, context_length=context_length, mem_fraction=mem_fraction)
    control = next(s for s in previous if s['name'] == 'fusion8_d6_b2')
    def variant(name, **env):
        return dict(control, name=name, env={**control['env'], **env})
    ancestry = dict(LOOPSPEC_Q1_TREE_ANCESTOR_GATE='q2_consistent')
    computed = dict(LOOPSPEC_Q1_TREE_COMPUTED_LOGITS='available')
    return [*previous[:3], variant('fusion_previous'),
        variant('fusion_ancestor', **ancestry),
        variant('fusion_final_yield', **ancestry,
            LOOPSPEC_Q1_TREE_FINAL_YIELD_BUDGET='cap',
            LOOPSPEC_Q1_TREE_FINAL_YIELD_MIN='4',
            LOOPSPEC_Q1_TREE_FINAL_YIELD_THRESHOLD='1.25'),
        variant('fusion_computed', **ancestry, **computed),
        variant('fusion_anchor', **ancestry, **computed,
            LOOPSPEC_Q1_TREE_COMPUTED_ANCHOR='prefer'),
        variant('fusion_tile', **ancestry,
            LOOPSPEC_OURO_JOINT_Q1_TILE_BUDGET='cap')]


def selected_specs(model, selection, *, context_length=4096, mem_fraction=.55):
    """Re-run an explicit measured selection with fresh same-card controls.

    Reject a different target geometry or altered templates. Selection is a
    performance screen, not a mathematical guarantee or hidden default switch.
    """
    root = Path(selection)
    manifest = json.loads((root / 'manifest.json').read_text())
    config, _ = ouro_metadata(model)
    for key in ('model_type', 'total_ut_steps', 'num_hidden_layers', 'hidden_size',
                'vocab_size', 'num_attention_heads', 'num_key_value_heads', 'rope_theta'):
        if config.get(key) != manifest['model_config'].get(key):
            raise ValueError('selected Thinking profile has a different target geometry: ' + key)
    import hashlib
    for name in ('config.json', 'tokenizer_config.json'):
        if hashlib.sha256((Path(model) / name).read_bytes()).hexdigest() != manifest['model_metadata_sha256'][name]:
            raise ValueError('selected Thinking model metadata changed: ' + name)
    selected = json.loads((root / 'selection.json').read_text())['selected_spec']
    if selected is None:
        raise ValueError('screen contains no eligible measured Thinking candidate')
    choices = specs(model, context_length=context_length, mem_fraction=mem_fraction)
    selected = dict(selected, name='fusion_selected', model_path=str(Path(model).resolve()),
        context_length=context_length, mem_fraction_static=mem_fraction)
    return [*choices[:3], next(s for s in choices if s['name'] == 'fusion_previous'), selected]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--selected-from', type=Path)
    local, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    builder = specs if local.selected_from is None else lambda model, **kwargs: selected_specs(
        model, local.selected_from, **kwargs)
    run_family(spec_builder=builder, scope=__doc__)
