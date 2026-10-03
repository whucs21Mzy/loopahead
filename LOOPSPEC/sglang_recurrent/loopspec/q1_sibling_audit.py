"""CPU-only census of computed q1 siblings; never a state/KV reuse cache.

``final`` observations must be actual ordered commits, not speculative final
rows in a wide batch. Full context, absolute index and source-tree ancestry
are all required. Equal tokens/suffixes alone cannot establish an opportunity.
"""
from collections import Counter, OrderedDict
from dataclasses import dataclass


@dataclass(frozen=True)
class _SiblingRow:
    root_branch: int
    index: int
    context: tuple
    tokens: frozenset
    cycle: int


class Q1SiblingOpportunityAudit:
    def __init__(self, capacity=256, max_age_cycles=5):
        if capacity < 1 or max_age_cycles < 0:
            raise ValueError('invalid q1 sibling audit bound')
        self.capacity, self.max_age_cycles = capacity, max_age_cycles
        self.rows, self.q2_hits = OrderedDict(), OrderedDict()
        self.counts = Counter()

    def _expire(self, cycle):
        for key, row in tuple(self.rows.items()):
            if cycle - row.cycle > self.max_age_cycles:
                del self.rows[key]
                self.counts['expired_rows'] += 1
        for key, (_, created) in tuple(self.q2_hits.items()):
            if cycle - created > self.max_age_cycles:
                del self.q2_hits[key]
                self.counts['q2_hit_unresolved_expired'] += 1

    def register_tree(self, lane, tree, accepted_nodes, *, computed_nodes, cycle):
        """Register only computed direct siblings of the exact accepted path.

        Caller supplies actual computed node IDs, never captured graph width
        (which can include padding). No tensors are accessed or retained.
        """
        self._expire(cycle)
        accepted, computed = tuple(accepted_nodes), frozenset(computed_nodes)
        tokens, paths = tuple(tree.tokens), tuple(tuple(p) for p in tree.paths)
        if (not accepted or accepted[0] != 0 or not tokens or not lane.context
                or lane.context[-1] != tokens[0] or lane.token != tokens[0]
                or any(i < 0 or i >= len(tokens) for i in computed)
                or any(i not in computed for i in accepted)
                or not any(p[:len(accepted)] == accepted for p in paths)):
            raise ValueError('q1 sibling audit invalid computed/accepted tree')
        parents = {}
        for path in paths:
            if not path or path[0] != 0 or len(set(path)) != len(path):
                raise ValueError('q1 sibling audit invalid tree ancestry')
            for parent, child in zip(path, path[1:]):
                if not (0 <= parent < len(tokens) and 0 <= child < len(tokens)):
                    raise ValueError('q1 sibling audit invalid node index')
                if child in parents and parents[child] != parent:
                    raise ValueError('q1 sibling audit multiple node parents')
                parents[child] = parent
        self.counts['trees'] += 1
        accepted_set = set(accepted)
        context = tuple(lane.context)
        added = 0
        for offset, parent in enumerate(accepted):
            if offset:
                context += (tokens[parent],)
            siblings = frozenset(tokens[node] for node in computed
                                 if node not in accepted_set and parents.get(node) == parent)
            if not siblings:
                continue
            row = _SiblingRow(lane.branch, lane.index + offset, context, siblings, cycle)
            key = (row.root_branch, row.index, row.context)
            self.rows.pop(key, None)
            self.rows[key] = row
            self.counts['registered_rows'] += 1
            self.counts['registered_candidates'] += len(siblings)
            added += len(siblings)
            while len(self.rows) > self.capacity:
                self.rows.popitem(last=False)
                self.counts['evicted_rows'] += 1
        self.counts['trees_without_siblings'] += added == 0
        return added

    @staticmethod
    def _ancestry(branch, parents):
        seen = set()
        while branch is not None:
            if branch in seen:
                raise ValueError('q1 sibling audit cyclic lane ancestry')
            seen.add(branch)
            branch = parents.get(branch)
        return seen

    def observe(self, lane, kind, prediction, *, cycle, parents):
        """Return a metadata opportunity, never permission to skip a model.

        q2==q1 is explicitly excluded: its existing main branch needs no sibling
        cache. ``final`` must be called on the ordered committed lane only.
        """
        if kind not in ('q2', 'final'):
            raise ValueError('q1 sibling audit endpoint must be q2 or final')
        self._expire(cycle)
        c = self.counts
        c[kind + '_observations'] += 1
        identity = (lane.branch, lane.index, tuple(lane.context))
        receipt = self.q2_hits.pop(identity, None) if kind == 'final' else None
        if receipt is not None:
            c['q2_hit_final_selected' if receipt[0] == prediction
              and prediction != lane.first_token else 'q2_hit_final_rejected'] += 1
            c['q2_hit_final_age_cycles'] += cycle - receipt[1]
        if lane.first_token is None:
            c[kind + '_no_q1'] += 1
            return False
        if prediction == lane.first_token:
            c[kind + '_already_q1'] += 1
            return False
        c[kind + '_corrections'] += 1
        same_index = [row for row in self.rows.values() if row.index == lane.index]
        ancestry = self._ancestry(lane.branch, parents)
        exact = [row for row in same_index if row.context == tuple(lane.context)
                 and row.root_branch in ancestry and row.cycle <= cycle]
        if not exact:
            c[kind + ('_identity_mismatch' if same_index else '_no_row')] += 1
            return False
        c[kind + '_row_matches'] += 1
        matches = [row for row in exact if prediction in row.tokens]
        if not matches:
            c[kind + '_token_miss'] += 1
            return False
        row = max(matches, key=lambda r: r.cycle)
        age = cycle - row.cycle
        c[kind + '_hits'] += 1
        c[kind + '_hit_age_cycles'] += age
        c[kind + '_max_hit_age_cycles'] = max(c[kind + '_max_hit_age_cycles'], age)
        if kind == 'q2':
            self.q2_hits.pop(identity, None)
            self.q2_hits[identity] = (prediction, cycle)
            while len(self.q2_hits) > self.capacity:
                self.q2_hits.popitem(last=False)
                c['q2_hit_unresolved_evicted'] += 1
        return True

    def metrics(self):
        result = dict(self.counts)
        result.update(pending_rows=len(self.rows), pending_q2_hits=len(self.q2_hits))
        return {'q1_tree_sibling_' + key: value for key, value in result.items()}
