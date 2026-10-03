"""Ownership/shape rules for a shared causal block-final/continuation graph."""


def split_final_slots(prefix: int, slots: tuple[int, ...], suffix_width: int):
    """Disjoint owners retain the same absolute causal token positions."""
    if prefix < 0 or not 0 < suffix_width < len(slots):
        raise ValueError('merged final requires nonempty block suffix and tail')
    if len(set(slots)) != len(slots):
        raise ValueError('merged final KV slots must be unique')
    return slots[:suffix_width], prefix + suffix_width, slots[suffix_width:]


def eligible_tail(lanes, *, block_lane, nodes, stages, stop, q2_depth, maximum):
    """Select an exact-context monotone tail, past its normal q2 birth.

    All tokens remain speculative until the parent's final authorizes them.
    """
    prefix = block_lane.context + tuple(node.token for node in nodes[1:])
    expected_token = nodes[-1].prediction
    selected = []
    for lane in lanes[:maximum]:
        if (lane.index != block_lane.index + len(nodes) + len(selected)
                or lane.token != expected_token
                or lane.context != prefix + (lane.token,)
                or lane.state is None or not max(0, q2_depth) < lane.stage < stop <= stages
                or (selected and (lane.parent_branch != selected[-1].branch
                                  or lane.stage > selected[-1].stage))):
            break
        selected.append(lane)
        prefix = lane.context
        # Construction hint only; never used for final publication.
        expected_token = lane.first_token
    return tuple(selected)
