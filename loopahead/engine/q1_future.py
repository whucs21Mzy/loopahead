"""Exact-context, draft-only q1 readouts ahead of final authorization.

No token history, hidden state or KV is published by this cache. In particular,
a tail readout belongs to the tail input, NOT to its predicted bonus input.
"""
from collections import OrderedDict


class FutureQ1Logits:
    def __init__(self, max_rows=256):
        if max_rows < 1:
            raise ValueError('future q1 cache must have positive capacity')
        self.max_rows = max_rows
        self.rows = OrderedDict()
        self.staged = self.accepted_staged = self.offpath_staged = 0
        self.hits = self.accepted_hits = self.offpath_hits = self.delayed = 0
        self.pruned = self.evicted = self.bonus_present = self.bonus_missing = 0
        self.prune_calls = self.preserved_after_prune = 0

    def stage(self, context, tree, topk, accepted_nodes, *, available_cycle, bonus_token):
        context = tuple(context)
        if not context or context[-1] != tree.tokens[0]:
            raise ValueError('future q1 root context mismatch')
        if len(topk) != tree.node_count:
            raise ValueError('future q1 rows must align with all real tree nodes')
        accepted = set(accepted_nodes)
        paths = {node:context[:-1] + (int(tree.tokens[node]),)
                 for node in getattr(tree, 'repair_roots', ())}
        for path in tree.paths:
            for depth, node in enumerate(path):
                node_context = context + tuple(tree.tokens[item] for item in path[1:depth+1])
                previous = paths.setdefault(node, node_context)
                if previous != node_context:
                    raise ValueError('tree node has ambiguous future context')
        for node, row in enumerate(topk):
            if not row:
                continue
            key = paths[node]
            self.rows[key] = (tuple(row), available_cycle, node in accepted)
            self.rows.move_to_end(key)
            self.staged += 1
            self.accepted_staged += node in accepted
            self.offpath_staged += node not in accepted
        while len(self.rows) > self.max_rows:
            self.rows.popitem(last=False)
            self.evicted += 1
        tail = context + tuple(tree.tokens[node] for node in accepted_nodes[1:])
        present = tail + (int(bonus_token),) in self.rows
        self.bonus_present += present
        self.bonus_missing += not present

    def lookup(self, context, *, cycle=None, record=True):
        key = tuple(context)
        found = self.rows.get(key)
        if found is None:
            return None
        row, available, accepted = found
        if cycle is not None and cycle < available:
            if record:
                self.delayed += 1
            return None
        if record:
            self.hits += 1
            self.accepted_hits += accepted
            self.offpath_hits += not accepted
            self.rows.move_to_end(key)
        return row

    def prune(self, committed_context):
        committed = tuple(committed_context)
        # Retain only future rows compatible with every authoritative token.
        # Discard consumed inputs too: their ordinary q1 row promotes normally.
        stale = [key for key in self.rows if len(key) < len(committed)
                 or key[:len(committed)] != committed]
        for key in stale:
            del self.rows[key]
        self.pruned += len(stale)
        self.prune_calls += 1
        # Repeated observations, NOT distinct useful/committed output tokens.
        self.preserved_after_prune += len(self.rows)

    def chain_length(self, context, limit, *, cycle=None):
        """Predicted input-chain length from exact rows, not final acceptance."""
        current = tuple(context)
        length = 1
        while length < limit:
            row = self.lookup(current, cycle=cycle, record=False)
            if not row or row[0] < 0:
                break
            current += (int(row[0]),)
            length += 1
        return length

    def metrics(self):
        return {'q1_tree_coverage_future_' + name: getattr(self, name) for name in
                ('staged', 'accepted_staged', 'offpath_staged', 'hits', 'accepted_hits',
                 'offpath_hits', 'delayed', 'pruned', 'evicted', 'bonus_present', 'bonus_missing',
                 'prune_calls', 'preserved_after_prune')}
