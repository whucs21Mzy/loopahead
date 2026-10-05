from types import SimpleNamespace as NS

import pytest

from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor


def executor(mode, normal, *, k_max=12):
    shapes = {(n, t) for n in range(1, 17) for t in (1, 4, 8, 12)}
    joint = NS(shapes=shapes, cycle=NS(enabled=True,
        shapes={shape for shape in shapes if shape[0] <= k_max}))
    graph = NS(raven_joint_core=joint, q1_tree_graph_widths=(1, 4, 8, 12))
    ex = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
    ex._joint_tree_budget_mode = mode
    ex._joint_tree_base_budget = 8
    ex.echo_q1_tree_nodes = 12
    ex._q1_tree_coverage = {}
    ex.request = NS(_joint_q1_normal_width=normal,
                    runner=NS(decode_cuda_graph_runner=graph))
    return ex


@pytest.mark.parametrize('mode,normal,budget', [
    ('off', 4, 8), ('cap', 4, 8), ('fill', 4, 12),
    ('cap', 8, 8), ('fill', 8, 8), ('cap', 9, 4), ('fill', 12, 4),
    ('fill', 0, 8), ('fill', 13, 8),
])
def test_runtime_budget_respects_base_capacity_and_normal_batch(mode, normal, budget):
    ex = executor(mode, normal)
    assert ex._joint_q1_tree_budget(12) == budget
    assert ex._q1_tree_coverage['tile_budget_calls'] == 1
    assert ex._q1_tree_coverage[f'tile_budget_normal_{normal}_budget_{budget}'] == 1


def test_runtime_does_not_exchange_fused_k_for_smaller_tree():
    ex = executor('cap', 9, k_max=8)
    assert ex._joint_q1_tree_budget(12) == 8
    assert ex._q1_tree_coverage['tile_budget_unsupported_normal_width'] == 1


def test_default_budget_needs_no_joint_runtime():
    ex = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
    assert ex._joint_q1_tree_budget(8) == 8


def test_ouro_uses_its_actual_joint_backend_and_keeps_the_tree_in_the_batch():
    ex = executor('cap', 9)
    graph = ex.request.runner.decode_cuda_graph_runner
    graph.ouro_joint_core = graph.raven_joint_core
    del graph.raven_joint_core
    assert ex._joint_q1_tree_budget(12) == 4
    assert ex._q1_tree_coverage['tile_budget_reduced'] == 1
