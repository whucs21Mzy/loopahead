"""CPU receipts for expanding below a live, already-computed q1 input.

An anchor is NOT a new lane and its state is never installed on a child. Its
native argmax fixes the first edge; a child's own q1 still runs under that
child's complete prefix. No tensor, CUDA event or mutable KV operation belongs
here. Graph execution and FINAL authorization remain the ordinary runtime's.
"""
from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace


@dataclass(frozen=True, slots=True)
class CompletedQ1Anchor:
    branch: int
    index: int
    token: int
    context: tuple[int, ...]
    state: int
    stage: int
    prediction: int
    topk: tuple[int, ...]
    position: int
    source: str


def repair_anchor_scope(parent, child, policy, *, early=False):
    """A selected wavefront, or an existing bounded physically computed head.

    Early expansion consumes no new dormant admission: the native bonus must
    already be an admitted cold tail under the same policy's identity receipt.
    Neither q1 topk[0] nor a suffix automaton entry can certify that edge.
    """
    if parent is None or policy is None or policy.wavefront is None:
        return False
    if parent.q1_repair_parked or child.q1_repair_parked:
        return False
    if not parent.q1_repair_dormant and not child.q1_repair_dormant:
        return policy.wavefront.contains(parent)
    return bool(early and parent.q1_repair_dormant and child.q1_repair_dormant
        and parent.q1_repair_computed_causal
        and policy.receipts.get(parent.branch) == (parent.index, parent.token, parent.context)
        and policy.receipts.get(child.branch) == (child.index, child.token, child.context)
        and child.q1_repair_depth == parent.q1_repair_depth + 1
        and child.q1_repair_depth < policy.span
        and child.parent_branch == parent.branch and child.index == parent.index + 1
        and child.token == parent.first_token
        and child.context == parent.context + (child.token,))


def completed_q1_anchor(parent, child, cache, *, steps, stages,
                        prefill_len, cycle, committed_length, committed_context):
    """Bind a live ordinary/bonus input, not a suffix-key or a parent guess."""
    if parent is None or cache is None:
        return None
    if (steps < 1 or stages <= steps or child.stage != 0 or child.state is not None
            or child.prefetched_q1 is not None or child.origin_stage != steps - 1
            or parent.branch != child.parent_branch or parent.index + 1 != child.index
            or parent.state is None or not steps <= parent.stage < stages
            or parent.stage % steps or parent.first_token != child.token
            or not parent.context or parent.context[-1] != parent.token
            or tuple(child.context) != tuple(parent.context) + (child.token,)
            or not parent.q1_topk or parent.index < committed_length
            or getattr(parent, 'q1_block_suspended', False)
            or getattr(parent, 'raven_private_row', None) is not None):
        return None
    committed = tuple(committed_context)
    if tuple(parent.context[:len(committed)]) != committed:
        return None
    position = prefill_len + parent.index
    row = cache.lookup(parent.context, cycle=cycle, record=False,
                       input_index=parent.index, position=position)
    topk = tuple(dict.fromkeys(int(t) for t in parent.q1_topk if int(t) >= 0))
    if row is None or row != topk:
        return None
    stored = cache.rows[tuple(parent.context)]
    return CompletedQ1Anchor(parent.branch, parent.index, parent.token,
        tuple(parent.context), parent.state, parent.stage, parent.first_token,
        row, position, stored.source)


def anchor_is_live(anchor, parent, child, *, steps, stages):
    """Reject recycling/reparenting/rollback; never rewind the actual anchor."""
    return bool(parent is not None
        and (parent.branch, parent.index, parent.token, tuple(parent.context), parent.state,
             parent.first_token) == (anchor.branch, anchor.index, anchor.token,
                                    anchor.context, anchor.state, anchor.prediction)
        and anchor.stage <= parent.stage < stages and parent.stage % steps == 0
        and tuple(dict.fromkeys(int(t) for t in parent.q1_topk if int(t) >= 0)) == anchor.topk
        and not getattr(parent, 'q1_block_suspended', False)
        and getattr(parent, 'raven_private_row', None) is None
        and child.stage == 0 and child.state is None and child.prefetched_q1 is None
        and child.parent_branch == anchor.branch and child.index == anchor.index + 1
        and child.origin_stage == steps - 1 and child.token == anchor.prediction
        and tuple(child.context) == anchor.context + (anchor.prediction,))


def anchor_role_receipt(manager, anchor, *, steps, pre_attention, post_attention):
    """Require the existing input's exact, materialized q1 role KV cursors.

    seq_len includes the already-processed input. CPU q1 readout completion is
    the producer milestone; normal tree launch supplies its usual stream event.
    A speculative long cursor or an unfinished lazy mapping is not sufficient.
    """
    node = manager._branch_nodes.get(anchor.branch)
    if node is None:
        return None
    keys = ([('pre', 0)] if pre_attention else [])
    keys += [('core', stage) for stage in range(steps)]
    if post_attention:
        keys += [('post', steps - 1)]
    result = []
    for role, stage in keys:
        cursor = getattr(node, role + '_cursors').get(stage)
        if (cursor is None or cursor.seq_len != anchor.position + 1
                or cursor.pending_parent_req_pool_idx is not None
                or not cursor.owned_kv_slots):
            return None
        result.append((role, stage, cursor.req_pool_idx, cursor.seq_len,
                       cursor.owned_kv_slots[-1]))
    return tuple(result)


def successor_history(buffer, anchor, *, fallback=None, max_nodes=None, max_depth=None):
    """Discard the cached root and its known-wrong siblings before allocation.

    The anchor's native argmax is independent of top-k's tie order. Preserved
    history tails remain heuristic candidates, not exact-context logit rows.
    The normal child allocator still owns the whole, unchanged GPU node budget.
    """
    if max_nodes is not None and max_nodes < 1 or max_depth is not None and max_depth < 1:
        raise ValueError('successor budget/depth must be positive')
    candidates = []
    for path in buffer.candidates:
        values = tuple(map(int, path))
        if not values or values[0] != anchor.token:
            raise ValueError('computed anchor history has a different input root')
        if len(values) > 1 and values[1] == anchor.prediction:
            candidates.append(values[1:])
    anchored = len(candidates)
    if fallback is not None:
        for path in fallback.candidates:
            values = tuple(map(int, path))
            if not values or values[0] != anchor.prediction:
                raise ValueError('computed anchor successor history root mismatch')
            candidates.append(values)
    if not candidates:
        candidates = [(anchor.prediction,)]
    # Refill may be a no-op. Supply a complete buffer even in that case,
    # rather than relying on logits expansion to construct its GPU metadata.
    nodes, parents, depths, children = [], [], [], []
    trie = {}
    count = 0
    for path in dict.fromkeys(candidates):
        branch = trie
        for depth, token in enumerate(path):
            if max_depth is not None and depth >= max_depth:
                break
            if token not in branch:
                if max_nodes is not None and count >= max_nodes:
                    break
                branch[token] = {}
                count += 1
            branch = branch[token]
    queue = deque((token, subtree, -1, 0) for token, subtree in trie.items())
    while queue:
        token, subtree, parent, depth = queue.popleft()
        index = len(nodes)
        nodes.append(token)
        parents.append(parent)
        depths.append(depth)
        children.append(bool(subtree))
        queue.extend((t, sub, index, depth + 1) for t, sub in subtree.items())
    masks = []
    for index, parent in enumerate(parents):
        mask = masks[parent].copy() if parent >= 0 else [0] * len(nodes)
        mask[index] = 1
        masks.append(mask)
    indices = []
    for index, has_children in enumerate(children):
        if has_children:
            continue
        path = []
        while index >= 0:
            path.append(index)
            index = parents[index]
        indices.append(list(reversed(path)))
    return SimpleNamespace(candidates=[[nodes[i] for i in path] for path in indices],
        tree_candidates=nodes, position_ids=depths, retrieve_indices=indices,
        attn_mask=masks, node_sources=['history'] * len(nodes)), anchored
