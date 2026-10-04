from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from benchmark_boundary_tail import TAIL, arms
from benchmark_boundary_chain import arms as chain_arms, SPAN
from benchmark_boundary_cached_chain import arms as cached_arms


def test_boundary_tail_only_changes_admission_not_tree_model_or_active_budget():
    specs = arms()
    assert len(specs) == 5 and specs[0]['arm'] == 'loopspec'
    aligned = specs[2]
    for spec in specs[2:]:
        assert (spec['K'], spec['nodes'], spec['depth'], spec['gate']) == (8, 8, 6, 2)
        assert spec['updates'] == 'q1'
        changed = {k for k in spec['env'] if spec['env'][k] != aligned['env'].get(k)}
        assert changed <= {TAIL}
        assert spec['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES'] == '4'
        assert spec['env']['LOOPSPEC_RAVEN_Q1_SIBLING_CAPACITY'] == '4'
        assert spec['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_SPAN'] == '2'
        assert spec['env']['LOOPSPEC_RAVEN_REPAIR_BOUNDARY_Q2_SUPPORT'] == '2'


def test_chain_admission_changes_span_not_active_budget_or_q1_evidence():
    specs = chain_arms()
    assert len(specs) == 6
    base = specs[2]
    for spec in specs[3:]:
        changed = {k for k in spec['env'] if spec['env'][k] != base['env'].get(k)}
        assert changed <= {TAIL, SPAN}
        assert spec['env'][SPAN] == '3'
        assert spec['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES'] == '4'
        assert spec['updates'] == 'q1'


def test_connected_cache_and_wavefront_share_the_same_physical_state_cap():
    specs = cached_arms()
    base = specs[2]
    for spec in specs[3:]:
        changed = {k for k in spec['env'] if spec['env'][k] != base['env'].get(k)}
        assert changed <= {SPAN, 'LOOPSPEC_RAVEN_Q1_SIBLING_LAYOUT', 'LOOPSPEC_RAVEN_Q1_SIBLING_PER_TREE'}
        assert (spec['nodes'], spec['depth'], spec['gate']) == (8, 6, 2)
        assert spec['env']['LOOPSPEC_RAVEN_Q1_SIBLING_CAPACITY'] == '4'
        assert spec['env']['LOOPSPEC_RAVEN_ORDINARY_REPAIR_LEAVES'] == '4'
        assert spec['env'][TAIL] == 'off'
