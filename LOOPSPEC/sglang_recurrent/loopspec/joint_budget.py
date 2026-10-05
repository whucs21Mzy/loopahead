"""Proposal-only q1 budgets for a captured ordinary/tree joint row tile.

This is an experiment, not a promise of equal compute cost: rows within one
GEMM M tile still incur attention, pre/post, and metadata work. It does not
change depth, iteration count, KV ownership, or final acceptance rules.
"""
from dataclasses import dataclass
from collections.abc import Iterable


def joint_core_backend(graph):
    """Dispatch by actual captured backend, not Raven's historical field name."""
    ouro = getattr(graph, 'ouro_joint_core', None)
    return ouro if ouro is not None else getattr(graph, 'raven_joint_core', None)


@dataclass(frozen=True)
class JointTreeBudget:
    budget: int
    reason: str
    graph_width: int | None
    normal_rows: int


def select_joint_tree_budget(
    budget: int,
    normal_rows: int,
    captured_widths: Iterable[int],
    joint_shapes: Iterable[tuple[int, int]],
    *,
    mode: str,
    maximum_budget: int | None = None,
    tile_rows: int = 16,
    minimum_nodes: int = 4,
) -> JointTreeBudget:
    """Select a semantic budget BEFORE candidate construction.

    ``cap`` cannot exceed the original budget. ``fill`` may use an explicit
    larger ``maximum_budget``. Pass the intersection with K-graph shapes when
    K replay is required; an unsupported shape never triggers a new capture.
    A normal width with no supported >=minimum_nodes bucket inside the tile
    retains the original budget. In particular, width-one trees are not
    substituted merely to make the row-count metric look smaller.
    """
    if mode not in {"off", "cap", "fill"}:
        raise ValueError("joint tree budget mode must be off/cap/fill")
    if budget < 1 or tile_rows < 1 or minimum_nodes < 2:
        raise ValueError("joint tree budgets require positive sizes and minimum_nodes >= 2")
    if maximum_budget is not None and maximum_budget < 1:
        raise ValueError("maximum joint tree budget must be positive")

    widths = tuple(sorted(set(captured_widths)))
    if any(width < 1 for width in widths):
        raise ValueError("captured tree widths must be positive")
    original_width = next((width for width in widths if width >= budget), None)

    def original(reason):
        return JointTreeBudget(budget, reason, original_width, normal_rows)

    if mode == "off":
        return original("disabled")
    if normal_rows <= 0:
        return original("no_normal_rows")

    shapes = set(joint_shapes)
    supported = tuple(width for width in widths if (normal_rows, width) in shapes)
    if not supported:
        return original("unsupported_normal_width")
    ceiling = budget if mode == "cap" else (
        budget if maximum_budget is None else maximum_budget
    )
    choices = [width for width in supported
               if minimum_nodes <= width <= ceiling and normal_rows + width <= tile_rows]

    # A semantic budget need not itself be a captured bucket. Retain it if
    # the graph that actually runs fits; e.g. budget7 / graph8 / normal4.
    ceiling_width = next((width for width in widths if width >= ceiling), None)
    if (ceiling >= minimum_nodes and ceiling_width in supported
            and normal_rows + ceiling_width <= tile_rows):
        selected, graph_width = ceiling, ceiling_width
    elif choices:
        selected = graph_width = max(choices)
    else:
        return original("no_supported_tile_budget")

    reason = "unchanged" if selected == budget else "expanded" if selected > budget else "reduced"
    return JointTreeBudget(selected, reason, graph_width, normal_rows)
