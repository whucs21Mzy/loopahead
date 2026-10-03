import pytest

from sglang_recurrent.loopspec.joint_budget import select_joint_tree_budget


WIDTHS = (1, 4, 8, 12)
SHAPES = tuple((normal, tree) for normal in range(1, 17) for tree in WIDTHS)


@pytest.mark.parametrize("normal", range(1, 13))
def test_fill_respects_captured_tile_and_maximum(normal):
    chosen = select_joint_tree_budget(8, normal, WIDTHS, SHAPES,
                                     mode="fill", maximum_budget=12)
    assert chosen.budget == (12 if normal <= 4 else 8 if normal <= 8 else 4)
    assert chosen.graph_width == chosen.budget
    assert normal + chosen.graph_width <= 16


@pytest.mark.parametrize("normal", range(1, 13))
def test_cap_never_expands_original_eight_node_budget(normal):
    chosen = select_joint_tree_budget(8, normal, WIDTHS, SHAPES,
                                     mode="cap", maximum_budget=12)
    assert chosen.budget == (8 if normal <= 8 else 4)
    assert chosen.reason == ("unchanged" if normal <= 8 else "reduced")


@pytest.mark.parametrize("normal,reason", [
    (0, "no_normal_rows"), (-1, "no_normal_rows"),
    (13, "no_supported_tile_budget"), (16, "no_supported_tile_budget"),
    (17, "unsupported_normal_width"),
])
def test_no_singleton_or_unsupported_normal_substitution(normal, reason):
    chosen = select_joint_tree_budget(8, normal, WIDTHS, SHAPES,
                                     mode="fill", maximum_budget=12)
    assert chosen.budget == chosen.graph_width == 8
    assert chosen.reason == reason


def test_semantic_budget_retained_when_rounded_graph_fits():
    chosen = select_joint_tree_budget(7, 4, WIDTHS, SHAPES, mode="cap")
    assert (chosen.budget, chosen.graph_width, chosen.reason) == (7, 8, "unchanged")
    chosen = select_joint_tree_budget(7, 9, WIDTHS, SHAPES, mode="cap")
    assert (chosen.budget, chosen.graph_width, chosen.reason) == (4, 4, "reduced")


def test_no_implicit_capture_and_no_width_one_optimization():
    widths = (1, 8, 12)
    shapes = tuple((9, width) for width in widths)
    chosen = select_joint_tree_budget(8, 9, widths, shapes, mode="cap")
    assert chosen.budget == 8 and chosen.reason == "no_supported_tile_budget"
    chosen = select_joint_tree_budget(8, 9, WIDTHS, ((9, 1), (9, 8)), mode="cap")
    assert chosen.budget == 8 and chosen.reason == "no_supported_tile_budget"


def test_required_k_graph_shape_intersection_preserves_original_fallback():
    # Caller supplies only shapes covered by both joined and full-K graphs.
    joined = set(SHAPES)
    k_shapes = {shape for shape in joined if shape[0] <= 8}
    chosen = select_joint_tree_budget(8, 9, WIDTHS, joined & k_shapes, mode="cap")
    assert chosen.reason == "unsupported_normal_width" and chosen.budget == 8


def test_fill_needs_explicit_larger_semantic_maximum():
    chosen = select_joint_tree_budget(8, 1, WIDTHS, SHAPES, mode="fill")
    assert chosen.budget == 8
    chosen = select_joint_tree_budget(8, 1, WIDTHS, SHAPES,
                                     mode="fill", maximum_budget=10)
    assert (chosen.budget, chosen.graph_width) == (10, 12)


def test_off_retains_budget_and_reports_actual_rounded_width():
    chosen = select_joint_tree_budget(7, 12, WIDTHS, SHAPES, mode="off")
    assert (chosen.budget, chosen.graph_width, chosen.reason) == (7, 8, "disabled")


@pytest.mark.parametrize("kwargs", [
    {"mode": "bad"}, {"mode": "cap", "minimum_nodes": 1},
    {"mode": "cap", "maximum_budget": 0}, {"mode": "cap", "tile_rows": 0},
])
def test_invalid_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        select_joint_tree_budget(8, 4, WIDTHS, SHAPES, **kwargs)
