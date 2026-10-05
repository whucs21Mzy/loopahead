"""Bounded reuse of a real q1 endpoint, never suffix/logit-only evidence.

Entries pin only the input's own physical role slots. A consumer installs its
own parent's prefixes, rather than borrowing a producer's mapping/ancestry.
Hidden and injection are detached before their ordinary bank row is advanced.
The cached prediction remains a draft; all remaining recurrence and FINAL
verification are unchanged. Different FINAL-prefix read bounds cannot hit.
"""
from collections import Counter, OrderedDict
from dataclasses import dataclass
from math import isfinite


def validate_q1_initial_state(pre):
    """Same input identity must imply the same initial recurrent hidden.

    Released Raven samples fresh hidden from the global RNG. Matching token
    histories do not make those draws interchangeable. Never silently change
    that policy to enable this experimental optimization.
    """
    if pre is None or not hasattr(pre, 'init_std'):
        raise ValueError('q1 state reuse requires known deterministic initial-state metadata')
    std = pre.init_std
    if std is None:
        return  # The pre output itself is deterministic recurrent hidden.
    if not isfinite(float(std)):
        raise ValueError('q1 state reuse requires a finite initial-state scale')
    if std <= 0:
        return
    if (getattr(pre, 'initial_state_seed', None) is None
            or getattr(pre, 'initial_hidden_by_position', None) is None):
        raise ValueError('q1 state reuse cannot reuse fresh stochastic Raven hidden; '
                         'an explicit deterministic position-indexed initializer is required')


def tree_input_contexts(root_context, root_index, tree):
    """Actual input identity of every evaluated node, not just greedy nodes."""
    root_context = tuple(root_context)
    if (root_index < 1 or not root_context or not tree.tokens
            or root_context[-1] != tree.tokens[0]
            or len(tree.depths) != len(tree.tokens) or tree.depths[0] != 0):
        raise ValueError('q1 state tree needs aligned actual root identity/depths')
    parents = {}
    for path in tree.paths:
        if not path or path[0] != 0:
            raise ValueError('q1 state tree path does not start at root')
        for parent, node in zip(path, path[1:]):
            if (not 0 <= parent < len(tree.tokens) or not 0 < node < len(tree.tokens)
                    or tree.depths[parent] + 1 != tree.depths[node]
                    or node in parents and parents[node] != parent):
                raise ValueError('q1 state tree has invalid/conflicting causal ancestry')
            parents[node] = parent
    if set(parents) != set(range(1, len(tree.tokens))):
        raise ValueError('q1 state tree contains an unreachable input')
    contexts = {0: root_context}
    for node in sorted(parents, key=lambda n: tree.depths[n]):
        contexts[node] = contexts[parents[node]] + (int(tree.tokens[node]),)
    return tuple((contexts[node], root_index + tree.depths[node]) for node in range(len(tree.tokens)))


@dataclass(frozen=True)
class CompletedQ1State:
    context: tuple
    input_index: int
    position: int
    prediction: int
    topk: tuple
    hidden: object
    injected: object
    roles: tuple
    cycle: int
    read_bound: int
    source: str


class Q1StateReuse:
    def __init__(self, retain_slots, release_slots, *, mode, capacity=8, ttl=5):
        if mode not in ('store', 'reuse') or capacity < 1 or ttl < 0:
            raise ValueError('invalid q1 state reuse mode/capacity/lifetime')
        self.retain_slots, self.release_slots = retain_slots, release_slots
        self.mode, self.capacity, self.ttl = mode, capacity, ttl
        self.entries, self.receipts, self.counts = OrderedDict(), {}, Counter()
        self.origin = self.position_origin = None
        self.committed_context = ()

    def _drop(self, context, reason):
        entry = self.entries.pop(context)
        self.release_slots(slot for _, _, slot in entry.roles)
        self.counts[reason] += 1

    def expire(self, cycle):
        for context, entry in tuple(self.entries.items()):
            if cycle - entry.cycle > self.ttl:
                self._drop(context, 'expired')

    def add(self, entry):
        context = tuple(entry.context)
        roles = tuple(entry.roles)
        keys = [(r, s) for r, s, _ in roles]
        slots = [slot for _, _, slot in roles]
        if (not context or entry.input_index < 1 or entry.position < 0
                or entry.cycle < 0 or not 0 <= entry.read_bound <= entry.position
                or entry.source not in ('ordinary', 'tree', 'cached')
                or entry.prediction < 0 or not entry.topk or not roles
                or len(set(keys)) != len(keys) or len(set(slots)) != len(slots)
                or any(r not in ('pre', 'core', 'post') or s < 0 or slot < 1
                       for r, s, slot in roles)):
            raise ValueError('q1 reuse needs complete input, readout and distinct owned role slots')
        origin, position_origin = entry.input_index - len(context), entry.position - entry.input_index
        if ((self.origin is not None and origin != self.origin)
                or (self.position_origin is not None and position_origin != self.position_origin)):
            raise ValueError('q1 reuse context/absolute position origin changed')
        committed = self.committed_context
        if committed and (len(context) < len(committed) or context[:len(committed)] != committed):
            self.counts['rejected_committed_prefix'] += 1
            return False
        previous = self.entries.get(context)
        if (previous is not None and previous.read_bound == entry.read_bound
                and previous.roles == roles):
            self.counts['duplicate_publications'] += 1
            return False
        # Validate/pin before replacing; a failed retain cannot free the old
        # entry. The caller snapshots on the normal producer stream.
        self.retain_slots(slots)
        if previous is not None:
            self._drop(context, 'replaced')
        self.origin, self.position_origin = origin, position_origin
        self.entries[context] = entry
        self.entries.move_to_end(context)
        self.counts['stored'] += 1
        self.counts['stored_' + entry.source] += 1
        self.counts['snapshot_bytes'] += sum(
            x.numel() * x.element_size() for x in (entry.hidden, entry.injected)
            if hasattr(x, 'numel'))
        while len(self.entries) > self.capacity:
            self._drop(next(iter(self.entries)), 'evicted')
        return True

    def find(self, lane, *, position, cycle, read_bound):
        self.expire(cycle)
        self.counts['lookups'] += 1
        if lane.stage != 0 or lane.state is not None or lane.prefetched_q1 is not None:
            self.counts['progress_preserved'] += 1
            return None
        entry = self.entries.get(tuple(lane.context))
        if entry is None:
            self.counts['misses'] += 1
            return None
        if (entry.input_index != lane.index or entry.position != position
                or not lane.context or lane.context[-1] != lane.token):
            self.counts['identity_misses'] += 1
            return None
        if entry.cycle > cycle:
            self.counts['not_ready'] += 1
            return None
        if entry.read_bound != read_bound:
            self.counts['read_bound_misses'] += 1
            return None
        self.counts['matches'] += 1
        if self.mode == 'store':
            self.counts['store_only_matches'] += 1
            return None
        return entry

    def capture_tree(self, root, tree, hidden, injected, records, topk, predictions,
                     *, position, cycle, read_bound):
        """Detach all existing real node rows BEFORE off-path KV is freed.

        Capture uses two bulk state copies, existing argmax/top-k readbacks,
        and read-only KV leases. No graph scratch/padding is retained. Pinning
        happens before finish_q1_tree releases its original off-path ownership.
        """
        if root.index < 1:
            return
        identities = tree_input_contexts(root.context, root.index, tree)
        count = len(identities)
        records = tuple(records)
        roles = [(role, stage) for role, stage, *_ in records]
        if (len(topk) != count or len(predictions) != count
                or any(not row for row in topk) or any(p < 0 for p in predictions)
                or hidden.ndim != 2 or injected.shape != hidden.shape
                or count > hidden.shape[0] or not records or len(set(roles)) != len(roles)):
            raise ValueError('q1 state tree needs all aligned real endpoint states/readouts/roles')
        seen = set()
        for role, stage, cursor, prefix, reserved in records:
            slots = tuple(reserved[:count])
            if (prefix != position or cursor.seq_len != prefix
                    or cursor.pending_parent_req_pool_idx is not None
                    or len(slots) != count or len(set(slots)) != count
                    or any(s < 1 for s in slots) or seen.intersection(slots)):
                raise ValueError('q1 state tree role slots/prefix/ownership are not ready')
            seen.update(slots)
        origin, position_origin = root.index - len(root.context), position - root.index
        if (self.origin is not None and origin != self.origin
                or self.position_origin is not None and position_origin != self.position_origin):
            raise ValueError('q1 state tree changed input origin')
        states, injections = hidden[:count].clone(), injected[:count].clone()
        for node, (context, index) in enumerate(identities):
            own_roles = tuple((r, s, slots[node]) for r, s, _, _, slots in records)
            self.add(CompletedQ1State(context, index, position + tree.depths[node],
                int(predictions[node]), tuple(topk[node]), states[node], injections[node],
                own_roles, cycle, read_bound, 'tree'))
        self.counts['early_tree_calls'] += 1
        self.counts['early_tree_nodes'] += count

    def installed(self, entry, lane, *, steps):
        if self.entries.get(tuple(entry.context)) is not entry:
            raise RuntimeError('q1 reuse consumed an expired/replaced entry')
        # Pin a separate cursor ownership before release of the cache lease.
        # No physical KV write/allocation or new model forward is involved.
        self.retain_slots(slot for _, _, slot in entry.roles)
        self.receipts[lane.branch] = (lane.index, tuple(lane.context))
        self.counts['reused'] += 1
        self.counts['reused_' + entry.source] += 1
        self.counts['avoided_core_row_iterations'] += steps
        self._drop(tuple(entry.context), 'consumed')

    def committed(self, lane, token):
        receipt = self.receipts.pop(lane.branch, None)
        if receipt is not None:
            if receipt != (lane.index, tuple(lane.context)):
                raise RuntimeError('reused q1 input changed before FINAL')
            self.counts['final_used'] += 1
        context = tuple(lane.context) + (int(token),)
        previous = self.committed_context
        if previous and (len(context) < len(previous) or context[:len(previous)] != previous):
            raise ValueError('q1 reuse committed context is not monotone')
        self.committed_context = context
        for key in tuple(self.entries):
            if len(key) < len(context) or key[:len(context)] != context:
                self._drop(key, 'pruned')

    def retain(self, lanes, cycle):
        self.expire(cycle)
        alive = {lane.branch for lane in lanes}
        for branch in tuple(self.receipts):
            if branch not in alive:
                del self.receipts[branch]
                self.counts['pruned_or_unconsumed'] += 1
        if not lanes:
            self.close()

    def close(self):
        for context in tuple(self.entries):
            self._drop(context, 'closed')
        self.counts['pruned_or_unconsumed'] += len(self.receipts)
        self.receipts.clear()

    def metrics(self):
        return {'q1_state_reuse_' + k: v for k, v in dict(self.counts,
            pending=len(self.entries),
            pending_slots=sum(len(e.roles) for e in self.entries.values()),
            unsettled_promotions=len(self.receipts)).items()}
