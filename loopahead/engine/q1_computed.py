"""Request-local, complete-context q1 readouts already present on the CPU.

This is proposal memory, not a hidden/KV cache or final-token authority. It
never computes logits, queries CUDA events or reads a device tensor. Input
index and absolute position bind the retained-context origin for the request.
In particular a parent's prediction is NOT the bonus input's own readout.
"""
from collections import Counter, OrderedDict
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ComputedQ1Row:
    topk: tuple[int, ...]
    input_index: int
    position: int
    available_cycle: int
    source: str


class ComputedQ1Logits:
    SOURCES = frozenset({'ordinary', 'cached', 'tree', 'bonus'})

    def __init__(self, max_rows=256):
        if max_rows < 1:
            raise ValueError('computed q1 cache must have positive capacity')
        self.max_rows = max_rows
        self.rows = OrderedDict()
        self.counts = Counter()
        self.context_origin = self.position_origin = None
        self.committed_context = ()

    def publish(self, context, topk, *, input_index, position, source, available_cycle):
        """Accept an existing q1 row only under its actual input identity."""
        context = tuple(context)
        row = tuple(dict.fromkeys(int(t) for t in topk if int(t) >= 0))
        if (not context or input_index < 1 or position < 0 or available_cycle < 0
                or source not in self.SOURCES):
            raise ValueError('invalid computed q1 input identity/source/timing')
        if not row:
            return False
        origin, position_origin = input_index - len(context), position - input_index
        if (self.context_origin is not None and origin != self.context_origin
                or self.position_origin is not None and position_origin != self.position_origin):
            raise ValueError('computed q1 context origin/absolute position changed')
        committed = self.committed_context
        if committed and (len(context) < len(committed) or context[:len(committed)] != committed):
            self.counts['rejected_committed_prefix'] += 1
            return False
        self.context_origin, self.position_origin = origin, position_origin
        self.counts['publications'] += 1
        self.counts['published_' + source] += 1
        previous = self.rows.get(context)
        if previous is not None and previous.topk == row and previous.available_cycle <= available_cycle:
            # Keep earliest real availability, not the newest lane's delay.
            self.counts['duplicates'] += 1
            return False
        self.counts['replaced'] += previous is not None
        self.rows[context] = ComputedQ1Row(row, input_index, position, available_cycle, source)
        self.rows.move_to_end(context)
        while len(self.rows) > self.max_rows:
            self.rows.popitem(last=False)
            self.counts['evicted'] += 1
        return True

    def lookup(self, context, *, cycle=None, record=True, input_index=None, position=None):
        context = tuple(context)
        found = self.rows.get(context)
        if found is None:
            if record:
                self.counts['misses'] += 1
            return None
        if (found.input_index != len(context) + self.context_origin
                or found.position != found.input_index + self.position_origin
                or input_index is not None and found.input_index != input_index
                or position is not None and found.position != position):
            if record:
                self.counts['identity_misses'] += 1
            return None
        if cycle is not None and cycle < found.available_cycle:
            if record:
                self.counts['delayed'] += 1
            return None
        if record:
            self.counts['hits'] += 1
            self.counts['hit_' + found.source] += 1
            self.rows.move_to_end(context)
        return found.topk

    def prune(self, committed_context):
        committed = tuple(committed_context)
        if (not committed or self.committed_context
                and (len(committed) < len(self.committed_context)
                     or committed[:len(self.committed_context)] != self.committed_context)):
            raise ValueError('computed q1 committed context is not monotone')
        self.committed_context = committed
        stale = [ctx for ctx in self.rows if len(ctx) < len(committed)
                 or ctx[:len(committed)] != committed]
        for ctx in stale:
            del self.rows[ctx]
        self.counts['pruned'] += len(stale)
        self.counts['prune_calls'] += 1

    def metrics(self):
        values = dict(self.counts)
        values['pending'] = len(self.rows)
        return {'q1_tree_coverage_computed_' + key: value for key, value in values.items()}
