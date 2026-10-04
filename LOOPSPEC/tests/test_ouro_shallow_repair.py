import importlib
from pathlib import Path
import sys

from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree, refill_tree_with_context_logits


def choices(root):
    sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
    module = importlib.import_module('benchmark_ouro_shallow_repair')
    return {spec['name']: spec for spec in module.arms(root)}


def test_repairs_keep_priority_control_but_only_change_spread_policy(tmp_path):
    arms = choices(tmp_path)
    for suffix in ('16_d6', '8_d4', '8_d6'):
        priority = arms['priority' + suffix]
        repair = arms['repair' + suffix]
        assert {k for k in repair['env'] if repair['env'][k] != priority['env'][k]} == {
            'LOOPSPEC_Q1_TREE_RESERVE_POLICY'}
        assert {k:v for k,v in repair.items() if k not in ('name','env')} == {
            k:v for k,v in priority.items() if k not in ('name','env')}


def test_strict_comparison_excludes_output_and_prompt_mismatches(tmp_path):
    choices(tmp_path)
    module = importlib.import_module('benchmark_ouro_shallow_repair')
    def row(prompt, ids, prompt_ids, seconds):
        return dict(prompt_id=prompt, round=0, output_ids=ids, prompt_token_ids=prompt_ids,
            metrics=dict(decode_tokens=len(ids), decode_seconds=seconds, pipeline_cycles=8))
    refs = [row(i, [1, 2], [90], 2) for i in range(3)]
    values = [row(0, [1, 2], [90], 1), row(1, [1, 3], [90], 1), row(2, [1, 2], [91], 1)]
    result = module.compare_output_subset(values, refs)
    assert result['exact_requests'] == 1 and result['strict_speedup'] == 2
    assert result['strict_matched']['tokens'] == result['strict_reference']['tokens'] == 2
    assert module.compare_output_subset(values, [])['strict_speedup'] is None


@pytest.mark.parametrize('name,nodes,depth', [
    ('q1_suffix2_compact_b2', 16, 6), ('budget16_d4', 16, 4),
    ('budget8_d6', 8, 6), ('budget8_d4', 8, 4),
    ('priority16_d6', 16, 6), ('repair16_d6', 16, 6),
    ('priority8_d4', 8, 4), ('repair8_d4', 8, 4),
    ('priority8_d6', 8, 6), ('repair8_d6', 8, 6)])
def test_commands_have_correct_budget_depth_and_unchanged_final_work(tmp_path, name, nodes, depth):
    import json
    spec = choices(tmp_path)[name]
    from benchmark_chat_exploration import build_command
    (tmp_path/'ouro_prompts.json').write_text(json.dumps([dict(eos_token_ids=[2])]))
    command, env, mode, _ = build_command(tmp_path, tmp_path/'arm', 8, 'ouro', spec,
        rounds=2, ids=[0], cap=512)
    assert (mode, spec['nodes'], spec['depth'], spec['K'], spec['gate']) == ('online'+str(nodes), nodes, depth, 1, 2)
    assert command[command.index('--tree-depth') + 1] == str(depth)
    assert command[command.index('--block-min-tokens') + 1] == str(min(6, depth))
    assert '--respect-eos' in command and '--q1-only' not in command
    assert env['LOOPSPEC_OURO_JOINT_Q1_CORE'] == 'joined'
    assert env['LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS'] == ('4,8' if nodes == 8 else '4,8,16')
    assert env['LOOPSPEC_Q1_TREE_STRUCTURE_LEDGER'] == '1'
    assert env['LOOPSPEC_Q1_TREE_EXPANSION_BREADTH'] == '2'
    assert env['LOOPSPEC_ECHO_UPDATE_LEVELS'] == 'q1'
    assert env.get('LOOPSPEC_Q1_TREE_BONUS_PROBE', '0') == '0'


@pytest.mark.parametrize('nodes,depth', [(8, 4), (8, 6), (16, 6)])
def test_spread_keeps_same_main_chain_but_repairs_first_two_positions(nodes, depth):
    # With only two available backup slots, spread repairs at root/depth 1,
    # whereas breadth spends both slots on siblings at the root.
    class Memory:
        def lookup_topk(self, context, overlay, current_cycle=None):
            return (context[-1] + 1, context[-1] + 100, context[-1] + 200), 'overlay'
    def tree(policy):
        buffer, _ = refill_tree_with_context_logits(NS(candidates=[[1]]), root_token=1,
            context=(90, 1), memory=Memory(), branch_overlay=(), max_nodes=nodes,
            breadth=3, spine_first=True, max_depth=depth, spine_reserve_nodes=2,
            q1_priority=True, reserve_policy=policy)
        return EchoQ1Tree.from_buffer(buffer, 1)
    plain, repaired = tree('breadth'), tree('spread')
    for candidate in (plain, repaired):
        assert candidate.node_count <= nodes and max(candidate.depths) < depth
        assert tuple(range(1, depth+1)) in [tuple(candidate.tokens[i] for i in path) for path in candidate.paths]
    if nodes == 8 and depth == 6:
        assert 102 in repaired.tokens and 201 not in repaired.tokens
        assert 201 in plain.tokens and 102 not in plain.tokens
