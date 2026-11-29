"""Bounded ownership of already-computed off-path q1 nodes, not new drafts.

Direct children of the accepted path, and optionally their computed greedy
suffix, qualify. Entries own their physical
role slots until either transferred to a real child cursor or explicitly freed.
They never own/alias graph scratch, and never authorize final submission.
"""
from collections import Counter, OrderedDict
from dataclasses import dataclass
import time


def sibling_candidates(root, tree, accepted, predictions=None):
    accepted = tuple(accepted)
    if (not accepted or accepted[0] != 0 or root.token != tree.tokens[0]
            or not root.context or root.context[-1] != root.token
            or not any(tuple(p[:len(accepted)]) == accepted for p in tree.paths)):
        raise ValueError('invalid sibling cache accepted path')
    edges = {}
    for path in tree.paths:
        for parent, node in zip(path, path[1:]):
            if node in edges and edges[node] != parent:
                raise ValueError('sibling node has multiple parents')
            edges[node] = parent
    selected = set(accepted)
    context = tuple(root.context)
    result = []
    for offset, parent in enumerate(accepted):
        if offset:
            context += (tree.tokens[parent],)
        for node, source in edges.items():
            if source == parent and node not in selected:
                result.append((root.index + offset, context, node))
    if predictions is not None:
        if len(predictions) != len(tree.tokens):
            raise ValueError('sibling continuation requires all actual q1 argmax rows')
        # Extend each independent off-path root only along its REAL q1 greedy
        # outputs. No extra model work, no unverified token or cross-branch KV.
        roots = tuple(result)
        for index, context, node in roots:
            while True:
                children = [child for child, parent in edges.items()
                            if parent == node and tree.tokens[child] == predictions[node]]
                if not children:
                    break
                if len(children) != 1:
                    raise ValueError('ambiguous sibling continuation token')
                context += (tree.tokens[node],)
                index += 1
                node = children[0]
                result.append((index, context, node))
    return tuple(result)


def repair_sibling_candidates(root, tree, accepted, predictions, topk, *, maximum=1,
                              layout='heads'):
    """Only computed top-2 corrections of the actual accepted q1 prefix.

    A node's own readout must be retained too. This never promotes a guessed
    continuation or increases the tree; earliest causal corrections win.
    ``chain`` spends the same retention cap on that correction's already
    computed own-argmax tail before a disconnected second correction head.
    """
    if (maximum < 1 or layout not in ('heads', 'chain')
            or len(predictions) != len(tree.tokens) or len(topk) != len(tree.tokens)):
        raise ValueError('selective sibling selection needs aligned actual readouts')
    parents = {root.index + offset: node for offset, node in enumerate(accepted)}
    selected = []
    for index, context, node in sibling_candidates(root, tree, accepted):
        source = parents[index]
        alternate = next((int(t) for t in dict.fromkeys(topk[source][:2])
                          if int(t) != predictions[source]), None)
        if alternate is not None and tree.tokens[node] == alternate:
            selected.append((index, context, node))
    if layout == 'heads':
        return tuple(selected[:maximum])
    edges = {child: parent for path in tree.paths for parent, child in zip(path, path[1:])}
    result = []
    for index, context, node in selected:
        result.append((index, context, node))
        while len(result) < maximum:
            children = [child for child, parent in edges.items()
                        if parent == node and tree.tokens[child] == predictions[node]]
            if not children:
                break
            if len(children) != 1:
                raise ValueError('ambiguous computed repair continuation')
            context += (tree.tokens[node],)
            index, node = index + 1, children[0]
            result.append((index, context, node))
        if len(result) >= maximum:
            break
    return tuple(result)


@dataclass
class SiblingState:
    root_branch: int
    parent_index: int
    parent_context: tuple
    token: int
    prediction: int
    topk: tuple
    hidden: object
    injected: object
    roles: tuple
    cycle: int
    repair_tail: bool = False

    @property
    def key(self):
        return self.root_branch, self.parent_index, self.parent_context, self.token


class Q1SiblingCache:
    def __init__(self, release, capacity=32, ttl=5, suffix=False, store_only=False, profile=False,
                 scope='all', per_tree=1, causal=False, layout='heads'):
        if (capacity < 1 or ttl < 0 or per_tree < 1 or scope not in ('all', 'repair')
                or layout not in ('heads', 'chain')):
            raise ValueError('invalid sibling cache bounds')
        if scope == 'repair' and suffix:
            raise ValueError('selective repair retains correction heads, not full sibling suffixes')
        if causal and scope != 'repair':
            raise ValueError('computed causal forks require selective repair ownership')
        if layout == 'chain' and scope != 'repair':
            raise ValueError('bounded correction chains require selective repair ownership')
        self.release, self.capacity, self.ttl = release, capacity, ttl
        self.scope, self.per_tree = scope, per_tree
        self.causal = causal
        self.layout = layout
        self.chain = scope == 'repair' and layout == 'chain'
        self.suffix = suffix
        self.store_only, self.profile = store_only, profile
        self.entries, self.counts = OrderedDict(), Counter()
        self.events, self.receipts = [], {}

    def begin_span(self, name, *, gpu=False):
        if not self.profile:
            return None
        started = time.perf_counter()
        first = last = None
        if gpu:
            import torch
            first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            first.record()
        return name, started, first, last

    def end_span(self, span):
        if span is None:
            return
        name, started, first, last = span
        if last is not None:
            last.record()
            self.events.append((name, first, last))
        self.counts[name + '_host_seconds'] += time.perf_counter() - started
        self.counts[name + '_calls'] += 1

    def promoted(self, lane, *, repair_tail=False):
        self.receipts[lane.branch] = (lane.index, tuple(lane.context), repair_tail)

    def committed(self, lane):
        # Installation is not success. Credit only the actual lane whose
        # fully-verified output was consumed by ordered submission.
        receipt = self.receipts.pop(lane.branch, None)
        if receipt is not None:
            if receipt[:2] != (lane.index, tuple(lane.context)):
                raise RuntimeError('promoted sibling changed context before final')
            self.counts['final_used'] += 1
            self.counts['chain_tail_final_used'] += bool(receipt[2])

    def retain(self, lanes):
        alive = {lane.branch for lane in lanes}
        for branch in tuple(self.receipts):
            if branch not in alive:
                del self.receipts[branch]
                self.counts['pruned_or_unconsumed'] += 1

    def _drop(self, key, reason):
        span = self.begin_span('release')
        entry = self.entries.pop(key)
        self.release(tuple(slot for _, _, slot in entry.roles))
        self.counts[reason] += 1
        self.counts['released_slots'] += len(entry.roles)
        self.end_span(span)

    def expire(self, cycle):
        for key, entry in tuple(self.entries.items()):
            if cycle - entry.cycle > self.ttl:
                self._drop(key, 'expired')

    def add(self, entry):
        if not entry.topk or not entry.roles:
            raise ValueError('cached sibling lacks real q1 readout/KV')
        slots = [slot for _, _, slot in entry.roles]
        if len(set(slots)) != len(slots):
            raise ValueError('sibling roles alias physical slots')
        if entry.key in self.entries:
            self._drop(entry.key, 'replaced')
        self.entries[entry.key] = entry
        self.counts['stored'] += 1
        self.counts['chain_tail_stored'] += entry.repair_tail
        self.counts['retained_slots'] += len(entry.roles)
        while len(self.entries) > self.capacity:
            self._drop(next(iter(self.entries)), 'evicted')

    def find(self, child, parents, cycle):
        self.expire(cycle)
        self.counts['lookups'] += 1
        if child.stage != 0 or child.state is not None or child.prefetched_q1 is not None:
            return None
        ancestors, branch = set(), child.parent_branch
        while branch is not None:
            if branch in ancestors:
                raise ValueError('cyclic sibling cache ancestry')
            ancestors.add(branch)
            branch = parents.get(branch)
        for entry in reversed(self.entries.values()):
            if (entry.root_branch in ancestors and entry.cycle <= cycle
                    and child.index == entry.parent_index + 1 and child.token == entry.token
                    and tuple(child.context) == entry.parent_context + (entry.token,)):
                return entry
        self.counts['misses'] += 1
        return None

    def transfer(self, entry):
        if self.entries.get(entry.key) is not entry:
            raise RuntimeError('sibling ownership was already consumed')
        del self.entries[entry.key]
        self.counts['reused'] += 1
        self.counts['chain_tail_reused'] += entry.repair_tail
        self.counts['transferred_slots'] += len(entry.roles)

    def close(self):
        for key in tuple(self.entries):
            self._drop(key, 'closed')
        self.counts['pruned_or_unconsumed'] += len(self.receipts)
        self.receipts.clear()

    def metrics(self):
        # Diagnostic arms ONLY. Resolve at report time, never synchronize an
        # installation or snapshot on the decode hot path. CUDA spans include
        # host enqueue gaps/stream contention, not pure isolated kernel time.
        for name, first, last in self.events:
            last.synchronize()
            self.counts[name + '_gpu_span_seconds'] += first.elapsed_time(last) / 1000
        self.events.clear()
        values = dict(self.counts)
        values['pending'] = len(self.entries)
        values['pending_slots'] = sum(len(e.roles) for e in self.entries.values())
        values['unsettled_promotions'] = len(self.receipts)
        return {'q1_sibling_cache_' + key: value for key, value in values.items()}
