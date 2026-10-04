"""One shallow repair, paid for by one deep leaf, with no extra target row.

Only pre-verification CPU q1 evidence is consulted. Keep the complete old
two-edge neighbourhood, all internal states/edges, and the captured width.
An existing deep leaf is removed: this is a budget tradeoff, not free reuse.
"""
from collections import Counter, deque
import time

from .echo_tree import EchoQ1Tree, _DraftBufferData


def parents_of(tree):
    parents = [None] * tree.node_count
    for path in tree.paths:
        for parent, child in zip(path, path[1:]):
            if parents[child] is not None and parents[child] != parent:
                raise ValueError('graft tree has conflicting ancestry')
            parents[child] = parent
    if any(p is None for p in parents[1:]):
        raise ValueError('graft tree has unreachable nodes')
    return parents


def replace_deep_leaf(tree, token, row, source, *, min_depth=3):
    """Rebuild causal metadata in BFS order; never remove an internal node."""
    if min_depth < 3:
        raise ValueError('root graft must preserve both shallow edge levels')
    parents = parents_of(tree)
    children = [[] for _ in parents]
    for node, parent in enumerate(parents[1:], 1):
        children[parent].append(node)
    if token in (tree.tokens[i] for i in children[0]):
        return tree, None
    donors = [i for i in range(1, tree.node_count)
              if not children[i] and tree.depths[i] >= min_depth]
    if not donors:
        return tree, None
    donor = max(donors, key=lambda i: (tree.depths[i], i))
    donor_path = [donor]
    while parents[donor_path[-1]] is not None:
        donor_path.append(parents[donor_path[-1]])
    donor_tokens = tuple(tree.tokens[i] for i in reversed(donor_path))
    children[parents[donor]].remove(donor)
    children[0].append(donor)
    parents[donor] = 0
    order, queue = [], deque([0])
    while queue:
        node = queue.popleft()
        order.append(node)
        queue.extend(children[node])
    remap = {old: new for new, old in enumerate(order)}
    new_parents = [None if parents[i] is None else remap[parents[i]] for i in order]
    tokens = [int(token) if i == donor else tree.tokens[i] for i in order]
    depths, masks = [], []
    for i, parent in enumerate(new_parents):
        depths.append(0 if parent is None else depths[parent] + 1)
        mask = [0] * len(order) if parent is None else masks[parent].copy()
        mask[i] = 1
        masks.append(mask)
    paths = []
    for old in order:
        if children[old]:
            continue
        path = [remap[old]]
        while new_parents[path[-1]] is not None:
            path.append(new_parents[path[-1]])
        paths.append(list(reversed(path)))

    added_source = ('branch_overlay' if source in
        {'overlay', 'overlay_backoff', 'future', 'computed', 'witness'} else 'context_cache')
    old_sources = tree.sources or ('history',) * tree.node_count
    sources = [added_source if i == donor else old_sources[i] for i in order]
    ranks, rank_sources, draft_rows, draft_sources = (), (), (), ()
    if tree.draft_topk:
        old_ranks = tree.cached_q1_ranks or (None,) * tree.node_count
        old_rank_sources = tree.rank_sources or (None,) * tree.node_count
        old_draft_sources = tree.draft_topk_sources or (None,) * tree.node_count
        rank_map = {t: rank for rank, t in reversed(list(enumerate(row, 1)))}
        ranks = tuple(rank_map.get(tokens[i], 0) if new_parents[i] == 0
                      else old_ranks[old] for i, old in enumerate(order))
        rank_sources = tuple(source if new_parents[i] == 0 else old_rank_sources[old]
                             for i, old in enumerate(order))
        draft_rows = tuple(tuple(row) if old == 0 else () if old == donor
                           else tree.draft_topk[old] for old in order)
        draft_sources = tuple(source if old == 0 else None if old == donor
                              else old_draft_sources[old] for old in order)
    buffer = _DraftBufferData(tokens, depths, [[tokens[i] for i in p] for p in paths],
        masks, paths, sources, ranks, rank_sources, draft_rows, draft_sources)
    result = EchoQ1Tree.from_buffer(buffer, tree.tokens[0])
    if result.node_count != tree.node_count or max(result.depths) > max(tree.depths):
        raise RuntimeError('root graft changed the target row/depth ceiling')
    return result, dict(token=int(token), donor_tokens=donor_tokens,
        donor_depth=tree.depths[donor], candidate_rank=tuple(row).index(token) + 1,
        source=source, proposal_root_row=tuple(row), node_count=tree.node_count)


def shape(tree, memory, context, overlay, cycle, *, root_row=None):
    """Optional diagnostic shape, including the actual post-graft spine."""
    parents = parents_of(tree)
    children = [[] for _ in parents]
    for i, parent in enumerate(parents[1:], 1):
        children[parent].append(i)
    current, ctx, main = 0, tuple(context), 1
    while children[current]:
        row = root_row if current == 0 and root_row is not None else memory._lookup_topk_base(
            ctx, overlay, current_cycle=cycle, record_lookup=False)[0]
        child = (next((i for i in children[current] if tree.tokens[i] == row[0]), None)
                 if row else children[current][0] if len(children[current]) == 1 else None)
        if child is None:
            break
        current, ctx, main = child, ctx + (tree.tokens[child],), main + 1
    return dict(main_spine_nodes=main, non_spine_nodes=tree.node_count-main,
        branching_points=sum(len(c) > 1 for c in children), leaf_nodes=sum(not c for c in children),
        max_depth=max(tree.depths) + 1)


class Q1RootGraft:
    def __init__(self, mode, *, min_depth=3):
        if mode not in {'cover', 'repair', 'novel'} or min_depth < 3:
            raise ValueError('root graft needs cover/repair/novel and donor depth >= 3')
        self.mode, self.min_depth, self.counts = mode, min_depth, Counter()

    def propose(self, tree, memory, lane, *, cycle):
        started = time.perf_counter()
        try:
            return self._propose(tree, memory, lane, cycle=cycle)
        finally:
            self.counts['prepare_seconds'] += time.perf_counter() - started

    def _propose(self, tree, memory, lane, *, cycle):
        self.counts['calls'] += 1
        base = memory._lookup_topk_base(lane.context, lane.q1_tree_logit_overlay,
            current_cycle=cycle, record_lookup=False, _evidence=True)
        if base.scope == 'full_context':
            self.counts['exact_root_skipped'] += 1
            return tree, None
        proposal = (memory.context_witness.choose(lane.context, base, cycle=cycle,
                    record=False, mode='repair') if self.mode != 'cover' else base)
        represented = {tree.tokens[i] for i in range(1, tree.node_count) if tree.depths[i] == 1}
        token = next((t for t in proposal.row or () if t not in represented), None)
        if token is None:
            self.counts['no_missing_candidate'] += 1
            return tree, None
        # The wider repair ablation often spends a leaf on an unchanged old
        # rank-four candidate. Novel-only admission leaves that tree intact;
        # do not skip a higher-ranked proposal to hunt for a novel lower one.
        if self.mode == 'novel' and token in (base.row or ()):
            self.counts['no_novel_candidate'] += 1
            return tree, None
        result, receipt = replace_deep_leaf(tree, token, proposal.row, proposal.source,
                                            min_depth=self.min_depth)
        if receipt is None:
            self.counts['no_deep_leaf'] += 1
            return tree, None
        receipt.update(root_index=lane.index, baseline_root_row=base.row or (),
            mode=self.mode, new_q1_evidence=token not in (base.row or ()))
        self.counts['applied'] += 1
        self.counts['novel_q1_candidates'] += receipt['new_q1_evidence']
        self.counts['existing_candidates'] += not receipt['new_q1_evidence']
        self.counts['donor_depth_' + str(receipt['donor_depth'])] += 1
        return result, receipt

    def selected(self, receipt, path):
        if receipt is None:
            return
        added = len(path.tokens) > 1 and path.tokens[1] == receipt['token']
        donor = receipt['donor_tokens']
        removed_needed = tuple(path.tokens) == donor[:-1] and path.next_token == donor[-1]
        receipt.update(added_q1_selected=added, removed_leaf_requested=removed_needed)
        self.counts['added_q1_selected'] += added
        self.counts['removed_leaf_requested'] += removed_needed
        self.counts['novel_removed_leaf_requested'] += removed_needed and receipt['new_q1_evidence']
        self.counts['novel_q1_selected'] += added and receipt['new_q1_evidence']

    def metrics(self):
        return {'q1_tree_coverage_root_graft_' + k: v for k, v in self.counts.items()}
