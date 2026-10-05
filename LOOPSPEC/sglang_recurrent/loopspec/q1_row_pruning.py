"""Request-local pruning of repeatedly unused q1 proposal edges.

Only predictions already read for the selected q1 path train this heuristic.
An unvisited parent is censored, not a negative observation. Token transitions
are draft-quality hints, NOT complete-context state/KV reuse or FINAL authority.
The original node budget remains available and periodic full-tree probes can
recover an edge after a context change. No device access or new forward occurs.
"""
from collections import Counter, OrderedDict, deque
from dataclasses import replace


def tree_parents(tree):
    parents = {}
    for path in tree.paths:
        for parent, child in zip(path, path[1:]):
            if child in parents and parents[child] != parent:
                raise ValueError('proposal node has conflicting parents')
            parents[child] = parent
    if (tree.depths[0] != 0 or set(parents) != set(range(1, tree.node_count))
            or any(parent >= child or tree.depths[parent] + 1 != tree.depths[child]
                   for child, parent in parents.items())):
        raise ValueError('proposal edges must be reachable in causal node order')
    return parents


def _builder_orders(tree, parents):
    orders = tree.builder_sibling_orders
    if orders:
        if (len(orders) != tree.node_count or orders[0] != 0
                or any(not isinstance(value, int) or value < 1 for value in orders[1:])):
            raise ValueError('proposal sibling ordinals must align with nodes')
        previous = {}
        for node in range(1, tree.node_count):
            parent = parents[node]
            if orders[node] <= previous.get(parent, 0):
                raise ValueError('proposal sibling ordinals must retain builder order')
            previous[parent] = orders[node]
        return orders
    counts = Counter()
    orders = [0]
    for node in range(1, tree.node_count):
        counts[parents[node]] += 1
        orders.append(counts[parents[node]])
    return tuple(orders)


def compact_tree(tree, kept):
    """Remove whole subtrees and remap every causal/diagnostic node field."""
    kept = tuple(kept)
    parents = tree_parents(tree)
    selected = set(kept)
    if (not kept or kept[0] != 0 or kept != tuple(sorted(selected))
            or any(node < 0 or node >= tree.node_count for node in kept)
            or any(parents[node] not in selected for node in kept if node)):
        raise ValueError('compaction must retain a sorted ancestor-closed root tree')
    if len(kept) == tree.node_count:
        return tree
    orders = _builder_orders(tree, parents)
    remap = {old: new for new, old in enumerate(kept)}
    paths = []
    for old_path in tree.paths:
        path = []
        for node in old_path:
            if node not in selected:
                break
            path.append(remap[node])
        path = tuple(path)
        if path not in paths:
            paths.append(path)
    paths = tuple(path for path in paths if not any(
        len(other) > len(path) and other[:len(path)] == path for other in paths))
    fields = {name: tuple(getattr(tree, name)[node] for node in kept)
              for name in ('tokens', 'depths', 'sources', 'cached_q1_ranks',
                           'rank_sources', 'draft_topk', 'draft_topk_sources')
              if getattr(tree, name)}
    return replace(tree, **fields, paths=paths,
        builder_sibling_orders=tuple(orders[node] for node in kept),
        ancestor_mask=tuple(tuple(tree.ancestor_mask[row][column] for column in kept)
                            for row in kept))


class Q1TreeRowPruner:
    def __init__(self, *, mode='prune', policy='edge', observations=3, window=6,
                 probe_interval=4, capacity=4096):
        if (mode not in ('shadow', 'prune') or not 1 <= observations <= window
                or policy not in ('edge', 'role') or probe_interval < 1 or capacity < 1):
            raise ValueError('invalid q1 row-pruning mode/window/probe/capacity')
        self.mode, self.policy = mode, policy
        self.observations, self.window = observations, window
        self.probe_interval, self.capacity = probe_interval, capacity
        self.edges, self.calls, self.counts = OrderedDict(), Counter(), Counter()

    def edge_key(self, tree, parent, child):
        # Preserve provenance: a miss on an approximate suffix proposal must
        # not blacklist a same-token exact-context or verified-history edge.
        source = tree.rank_sources[child] if tree.rank_sources else None
        if self.policy == 'role':
            # This is builder sibling order, NOT the verifier's logits rank.
            order = _builder_orders(tree, tree_parents(tree))[child]
            return (tree.depths[child], order,
                    tree.sources[child] if tree.sources else 'unknown', source)
        return (tree.tokens[parent], tree.tokens[child],
                tree.sources[child] if tree.sources else 'unknown', source)

    def propose(self, tree, graph_width):
        parents = tree_parents(tree)
        signature = ('role',) if self.policy == 'role' else (
            tree.tokens[0], tuple(tree.tokens[node]
            for node, parent in parents.items() if parent == 0))
        self.calls[signature] += 1
        if len(self.calls) > self.capacity:
            del self.calls[next(iter(self.calls))]
        self.counts['calls'] += 1
        self.counts['proposal_nodes'] += tree.node_count
        # Full probes are counted per head, not globally; a frequent unrelated
        # head cannot monopolize recovery of another cooled-down edge.
        if self.calls[signature] % self.probe_interval == 0:
            self.counts['full_probes'] += 1
            self.counts['executed_nodes'] += tree.node_count
            return tree
        kept = [0]
        alive = {0}
        for node in range(1, tree.node_count):
            parent = parents[node]
            if parent not in alive:
                self.counts['descendant_nodes_prunable'] += 1
                continue
            history = self.edges.get(self.edge_key(tree, parent, node))
            siblings = sorted(child for child, owner in parents.items() if owner == parent)
            protected = self.policy == 'role' and (
                node == siblings[0] or parent == 0 and node in siblings[:2])
            if (not protected and history is not None
                    and len(history) >= self.observations and not any(history)):
                self.counts['observed_miss_edges_prunable'] += 1
                continue
            kept.append(node)
            alive.add(node)
        candidate = compact_tree(tree, kept)
        self.counts['prunable_nodes'] += tree.node_count - candidate.node_count
        before, after = graph_width(tree.node_count), graph_width(candidate.node_count)
        self.counts['prunable_graph_rows'] += before - after
        # Logical deletions within an unchanged capture bucket save no model
        # rows. Keep ALL original candidates in that case (including repairs).
        if after == before:
            self.counts['unchanged_width'] += 1
            candidate = tree
        if self.mode == 'shadow':
            self.counts['executed_nodes'] += tree.node_count
            return tree
        self.counts['executed_nodes'] += candidate.node_count
        self.counts['removed_nodes'] += tree.node_count - candidate.node_count
        self.counts['removed_graph_rows'] += before - graph_width(candidate.node_count)
        self.counts['narrowed_calls'] += candidate is not tree
        return candidate

    def observe(self, tree, path):
        parents = tree_parents(tree)
        if (not path.node_indices or path.node_indices[0] != 0
                or tuple(tree.tokens[node] for node in path.node_indices) != path.tokens):
            raise ValueError('q1 row-pruning needs an aligned selected path')
        predictions = dict(zip(path.node_indices, (*path.tokens[1:], path.next_token), strict=True))
        for node, parent in parents.items():
            if parent not in predictions:
                continue  # Unvisited descendants are not rejected evidence.
            key = self.edge_key(tree, parent, node)
            history = self.edges.setdefault(key, deque(maxlen=self.window))
            history.append(tree.tokens[node] == predictions[parent])
            self.edges.move_to_end(key)
            self.counts['observed_edges'] += 1
            self.counts['matched_edges'] += history[-1]
        while len(self.edges) > self.capacity:
            self.edges.popitem(last=False)

    def metrics(self):
        values = dict(self.counts)
        values['role_policy'] = int(self.policy == 'role')
        return {'q1_tree_row_pruning_' + key: value for key, value in values.items()}
