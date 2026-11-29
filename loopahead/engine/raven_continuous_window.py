"""Reuse a root-owned q1 cache to close the gap to an existing next block.

No model calls, KV mutation or final authorization happen in this planner.
The first prototype stops *before* the next root. Its final bonus selects that
root; the existing per-role KV publish/reparent protocol remains authoritative.
"""
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class ContinuousWindow:
    nodes: tuple[Any, ...]
    lanes: tuple[Any, ...]
    next_root: Any | None
    base_width: int


def same_q1_node(left: Any, right: Any) -> bool:
    # A private copy can have a different state-bank slot. Immutable q1 role
    # slots identify its computation; token equality by itself is insufficient.
    return (left.token, left.prediction, left.role_kv_slots) == (
        right.token, right.prediction, right.role_kv_slots)


def continuous_goal_chain(head: Any, lanes: Sequence[Any], tracked: set[int], *,
                           stages: int, stride: int, maximum: int):
    """Computational targets for an already authorized head's cached q1 chain.

    No lane birth or stage mutation. Final authorization/KV readiness are NOT
    implied for descendants; actual launches must retain all original gates.
    """
    if stages <= 0 or stride <= 0 or stages % stride or maximum < 2:
        raise ValueError("invalid continuous goal schedule")
    nodes = head.raven_continuous_q1_nodes
    if not nodes or nodes[0].token != head.token or head.branch not in tracked:
        return ()
    result, parent = [(head, stages - stride)], head
    for offset, node in enumerate(nodes[1:maximum], 1):
        ceiling = stages - stride * (offset + 1)
        if ceiling < stride:
            break
        expected = head.context + tuple(item.token for item in nodes[1:offset + 1])
        children = [lane for lane in lanes if lane.branch in tracked
                    and lane.index == head.index + offset and lane.token == node.token
                    and lane.parent_branch == parent.branch and lane.context == expected
                    and lane.state is not None and stride <= lane.stage < stages
                    and lane.first_token == node.prediction]
        parent = max(children, key=lambda lane: lane.stage, default=None)
        if parent is None:
            break
        result.append((parent, max(parent.stage, ceiling)))
    return tuple(result)


def plan_continuous_window(root: Any, lanes: Sequence[Any], *, maximum: int,
                           q1_next_stage: int, stages: int,
                           policy: str = "bridge") -> ContinuousWindow | None:
    if maximum < 2 or not 0 < q1_next_stage < stages or policy not in ("bridge", "cached"):
        raise ValueError("invalid continuous window policy/schedule")
    block = root.q1_block
    if block is None or root.state is None or root.stage < q1_next_stage:
        return None
    nodes = root.raven_continuous_q1_nodes
    width = len(block.nodes)
    if (len(nodes) <= width or width >= maximum or not nodes[0].role_kv_slots
            or any(not same_q1_node(left, right) for left, right in zip(block.nodes, nodes))
            or any(left.prediction != right.token for left, right in zip(nodes, nodes[1:]))):
        return None
    path, previous = [root], root
    for offset, node in enumerate(nodes[1:min(len(nodes), maximum)], 1):
        context = root.context + tuple(item.token for item in nodes[1:offset + 1])
        choices = [lane for lane in lanes
                   if lane.index == root.index + offset and lane.token == node.token
                   and lane.context == context and lane.parent_branch == previous.branch
                   and q1_next_stage <= lane.stage <= previous.stage and lane.stage < stages
                   and lane.state is not None and lane.first_token == node.prediction
                   and (lane.prefetched_q1 is None or same_q1_node(lane.prefetched_q1, node))]
        previous = max(choices, key=lambda lane: lane.stage, default=None)
        if previous is None:
            break
        path.append(previous)
    if len(path) <= width:
        return None
    # Locate the existing next q1 block on this exact cache ancestry. It may
    # be the first node *after* the root's retained cache, hence include bonus.
    next_root, chosen_width = None, len(path)
    for offset in range(width + 1, len(path) + 1):
        parent = path[offset - 1]
        token = nodes[offset - 1].prediction
        context = root.context + tuple(item.token for item in nodes[1:offset]) + (token,)
        choices = [lane for lane in lanes
                   if lane.index == root.index + offset and lane.token == token
                   and lane.context == context and lane.parent_branch == parent.branch
                   and q1_next_stage <= lane.stage <= parent.stage and lane.stage < stages
                   and lane.state is not None and lane.q1_block is not None
                   and len(lane.q1_block.nodes) >= width]
        if choices:
            next_root = max(choices, key=lambda lane: lane.stage)
            chosen_width = offset
            break
    if policy == "bridge" and next_root is None:
        return None
    if policy == "cached":
        chosen_width = len(path)  # Width-matched widening control, no boundary targeting.
        if next_root is not None and next_root.index != root.index + chosen_width:
            next_root = None
    return ContinuousWindow(tuple(nodes[:chosen_width]), tuple(path[:chosen_width]), next_root, width)
