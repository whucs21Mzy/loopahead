import importlib
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.echo_tree import (
    EchoQ1Tree, refill_tree_with_context_logits)


def choices(root):
    sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
    return {spec['name']: spec for spec in importlib.import_module(
        'benchmark_ouro_shallow_cover').arms(root)}


@pytest.mark.parametrize('breadth', [2, 3, 4])
def test_shallow_control_only_changes_allocation(tmp_path, breadth):
    arms = choices(tmp_path)
    control = arms['priority16_d6' if breadth == 2 else 'uniform16_b' + str(breadth)]
    shallow = arms['shallow16_b' + str(breadth)]
    assert {key for key in control['env'] if control['env'][key] != shallow['env'][key]} == {
        'LOOPSPEC_Q1_TREE_RESERVE_POLICY'}
    assert {k:v for k,v in control.items() if k not in ('name', 'env')} == {
        k:v for k,v in shallow.items() if k not in ('name', 'env')}


@pytest.mark.parametrize('breadth', [2, 3, 4])
def test_command_preserves_node_depth_update_final_and_graph_settings(tmp_path, breadth):
    import json
    spec = choices(tmp_path)['shallow16_b' + str(breadth)]
    from benchmark_chat_exploration import build_command
    (tmp_path / 'ouro_prompts.json').write_text(json.dumps([dict(eos_token_ids=[2])]))
    command, env, mode, _ = build_command(tmp_path, tmp_path / 'arm', 8, 'ouro', spec,
        rounds=2, ids=[0], cap=512)
    assert (mode, spec['nodes'], spec['depth'], spec['K'], spec['gate']) == ('online16', 16, 6, 1, 2)
    assert '--respect-eos' in command and '--q1-only' not in command
    assert env['LOOPSPEC_Q1_TREE_EXPANSION_BREADTH'] == str(breadth)
    assert env['LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS'] == '4,8,16'
    assert env['LOOPSPEC_Q1_TREE_SHALLOW_DEPTH'] == '2'
    assert env['LOOPSPEC_OURO_JOINT_Q1_CORE'] == 'joined'
    assert env['LOOPSPEC_ECHO_UPDATE_LEVELS'] == 'q1'


@pytest.mark.parametrize('budget', [8, 12, 16])
@pytest.mark.parametrize('breadth', [2, 3, 4])
def test_preserves_depth6_spine_and_only_layers1_2_can_fork(budget, breadth):
    class Memory:
        def lookup_topk(self, context, overlay):
            return tuple(context[-1] + step for step in (1, 100, 200, 300)), 'overlay'
    # Include stale deep historical forks: strict fanout must also prune them.
    history = NS(candidates=[[1, 2, 3, 4, 5, 6], [1, 2, 3, 44, 45],
                             [1, 101, 102, 103, 104, 105]])
    buffer, _ = refill_tree_with_context_logits(history, root_token=1, context=(90, 1),
        memory=Memory(), branch_overlay=(), max_nodes=budget, breadth=breadth,
        spine_first=True, max_depth=6, spine_reserve_nodes=2, q1_priority=True,
        reserve_policy='shallow', shallow_repair_depth=2, collect_rank_stats=True)
    tree = EchoQ1Tree.from_buffer(buffer, 1)
    assert tree.node_count <= budget and max(tree.depths) == 5
    assert (1, 2, 3, 4, 5, 6) in [tuple(tree.tokens[i] for i in path) for path in tree.paths]
    parents = {}
    for route in tree.paths:
        for parent, child in zip(route, route[1:]):
            parents[child] = parent
    for parent in range(tree.node_count):
        count = sum(value == parent for value in parents.values())
        assert count <= (breadth if tree.depths[parent] < 2 else 1)
    for path in tree.paths:
        for offset, node in enumerate(path):
            assert {i for i, visible in enumerate(tree.ancestor_mask[node]) if visible} == set(path[:offset + 1])
    assert tree.draft_topk[0] == (2, 101, 201, 301)  # Full row, not expansion slice.


@pytest.mark.parametrize('priority,spine,depth', [(False, True, 6), (True, False, 6), (True, True, 0)])
def test_invalid_shallow_options_fail_safely(priority, spine, depth):
    with pytest.raises(ValueError):
        refill_tree_with_context_logits(NS(candidates=[[1]]), root_token=1, context=(90, 1),
            memory=NS(lookup_topk=lambda *args: (None, None)), branch_overlay=(),
            max_nodes=16, breadth=4, spine_first=spine, max_depth=depth,
            q1_priority=priority, reserve_policy='shallow')


def test_missing_context_evidence_does_not_invent_main_spine():
    buffer, _ = refill_tree_with_context_logits(NS(candidates=[[1]]), root_token=1,
        context=(90, 1), memory=NS(lookup_topk=lambda *args: (None, None)), branch_overlay=(),
        max_nodes=16, breadth=4, spine_first=True, max_depth=6, spine_reserve_nodes=2,
        q1_priority=True, reserve_policy='shallow')
    tree = EchoQ1Tree.from_buffer(buffer, 1)
    assert tree.tokens == (1,) and tree.paths == ((0,),)


def test_timing_only_disables_recording_without_changing_draft_or_kernels(tmp_path):
    original = choices(tmp_path)
    timed = {spec['name']: spec for spec in importlib.import_module(
        'benchmark_ouro_shallow_cover').arms(tmp_path, timing_only=True)}
    for name, spec in original.items():
        assert {k:v for k,v in spec.items() if k != 'env'} == {
            k:v for k,v in timed[name].items() if k != 'env'}
        if spec['arm'] == 'fusion':
            assert {k for k in spec['env'] if spec['env'][k] != timed[name]['env'][k]} == {
                'LOOPSPEC_Q1_TREE_STRUCTURE_LEDGER', 'LOOPSPEC_Q1_TREE_SURVIVAL_RECORDS'}
            assert timed[name]['env']['LOOPSPEC_Q1_TREE_STRUCTURE_LEDGER'] == '0'
            assert timed[name]['env']['LOOPSPEC_Q1_TREE_SURVIVAL_RECORDS'] == '0'


def test_timing_flag_is_consumed_before_common_argument_parser(tmp_path, monkeypatch):
    choices(tmp_path)
    module = importlib.import_module('benchmark_ouro_shallow_cover')
    original = ['benchmark', '--root', str(tmp_path), '--gpu', '8', '--timing-only']
    monkeypatch.setattr(sys, 'argv', original)
    def fake_core(*, arm_builder):
        assert sys.argv == ['benchmark', '--root', str(tmp_path), '--gpu', '8']
        assert all(spec['env']['LOOPSPEC_Q1_TREE_STRUCTURE_LEDGER'] == '0'
            for spec in arm_builder() if spec['arm'] == 'fusion')
    monkeypatch.setattr(module, 'core_main', fake_core)
    module.main()
    assert sys.argv is original
