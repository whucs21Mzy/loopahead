"""Fixed-budget independent q1 repair roots in the existing Ouro tree graph.

Every auxiliary row sees the same actual parent prefix and only its own token,
not the main root or another alternative. It supplies a cacheable real q1
endpoint, never an accepted token. Main greedy paths still start at node zero;
an auxiliary consumer must match the full input and finish remaining loops.
"""
from collections import Counter
from dataclasses import replace

from .q1_row_pruning import compact_tree, tree_parents


def repair_tokens(root, parent, *, maximum, committed_index, proposal_stage):
    """Use ONLY an already-read parent q1 row at the identical complete prefix."""
    if not 0 <= maximum <= 2:
        raise ValueError('root repair budget must be zero, one or two')
    if (not maximum or parent is None or committed_index is None or root.index <= committed_index
            or root.parent_branch != parent.branch or root.index != parent.index + 1
            or not parent.context or parent.context[-1] != parent.token
            or root.context != parent.context + (root.token,)
            or parent.stage <= proposal_stage or parent.first_token is None
            or not parent.q1_topk):
        return ()
    # A q2 disagreement prioritizes an already-observed alternate, but only
    # if it is also in this complete-context q1 top-k. q2 is not authority.
    ordered = tuple(parent.q1_topk)
    if parent.second_token is not None and parent.second_token in ordered:
        ordered = (parent.second_token,) + ordered
    result = []
    for token in ordered:
        token = int(token)
        if token >= 0 and token != root.token and token not in result:
            result.append(token)
        if len(result) == maximum:
            break
    return tuple(result)


def append_repair_roots(tree, tokens, *, budget):
    """Make a small forest without inventing a main-root/alternate-root edge.

    Preserve the first longest main path when possible. Remove off-spine
    leaves before shortening its tail; only the specified total budget counts.
    Independent roots intentionally have no entries in the main paths.
    """
    tokens = tuple(map(int, tokens))
    if (budget < 1 or tree.node_count > budget or tree.repair_roots
            or len(tokens) > 2 or len(set(tokens)) != len(tokens)
            or tree.tokens[0] in tokens or any(t < 0 for t in tokens)):
        raise ValueError('invalid fixed-budget root repair forest')
    if not tokens:
        return tree
    if budget <= len(tokens):
        raise ValueError('root repair forest must retain its main root')
    parents = tree_parents(tree)
    spine = set(max(tree.paths, key=len))
    kept = set(range(tree.node_count))
    while len(kept) + len(tokens) > budget:
        nonleaves = {parents[n] for n in kept if n}
        leaves = kept - nonleaves - {0}
        node = max(leaves, key=lambda n: (n not in spine, tree.depths[n], n))
        kept.remove(node)
    main = compact_tree(tree, tuple(sorted(kept)))
    n, count = main.node_count, main.node_count + len(tokens)
    mask = tuple(row + (False,) * len(tokens) for row in main.ancestor_mask)
    mask += tuple(tuple(col == row for col in range(count)) for row in range(n, count))
    values = dict(tokens=main.tokens + tokens, depths=main.depths + (0,) * len(tokens),
                  ancestor_mask=mask, repair_roots=tuple(range(n, count)))
    # Preserve alignment of optional diagnostic fields without making exact
    # verifier rank claims about the auxiliary input's unknown next logits.
    for name, extra in (('sources', 'branch_overlay'), ('cached_q1_ranks', None),
                        ('rank_sources', None), ('draft_topk', ()),
                        ('draft_topk_sources', None), ('builder_sibling_orders', 0)):
        old = getattr(main, name)
        if old:
            values[name] = old + (extra,) * len(tokens)
    return replace(main, **values)


class OuroRootRepairs:
    def __init__(self, maximum):
        if maximum not in (1, 2):
            raise ValueError('Ouro root repair row budget must be one or two')
        self.maximum, self.counts = maximum, Counter()

    def propose(self, tree, root, parent, *, budget, committed_index, proposal_stage):
        self.counts['calls'] += 1
        tokens = repair_tokens(root, parent, maximum=self.maximum,
                               committed_index=committed_index, proposal_stage=proposal_stage)
        if not tokens or budget <= len(tokens):
            self.counts['ineligible'] += 1
            return tree
        candidate = append_repair_roots(tree, tokens, budget=budget)
        self.counts['forests'] += 1
        self.counts['auxiliary_rows'] += len(tokens)
        self.counts['displaced_rows'] += tree.node_count - (candidate.node_count - len(tokens))
        self.counts['main_rows'] += candidate.node_count - len(tokens)
        return candidate

    def metrics(self):
        return {'ouro_root_repairs_' + k:v for k,v in self.counts.items()}
