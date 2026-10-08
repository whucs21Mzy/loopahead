"""CPU-only q1 update policy and evidence-use accounting.

These are proposal-memory observations, never token/KV authorization. Count
lookup events separately from distinct finally authorized input contexts.
"""
from collections import Counter, OrderedDict


UPDATE_TIMINGS = ('history_only', 'committed', 'early')


def parse_q1_update_timing(value):
    if value not in UPDATE_TIMINGS:
        raise ValueError('q1 logit update timing must be history_only, committed, or early')
    return value


class Q1UpdateTimingLedger:
    def __init__(self, *, max_contexts=512):
        if max_contexts < 1:
            raise ValueError('q1 timing ledger capacity must be positive')
        self.max_contexts = max_contexts
        self.counts = Counter()
        self.pending = OrderedDict()
        self.host_seconds = 0.0

    def lookup(self, context, row, source, *, cycle, committed_row):
        self.counts['lookups'] += 1
        if not row:
            self.counts['misses'] += 1
            return
        row = tuple(row)
        self.counts['hits'] += 1
        self.counts['source_' + str(source)] += 1
        if source in ('committed', 'backoff'):
            self.counts['committed_hits'] += 1
            return
        self.counts['provisional_hits'] += 1
        if committed_row is None:
            self.counts['provisional_no_global_row_hits'] += 1
        elif tuple(committed_row) == row:
            self.counts['provisional_same_global_row_hits'] += 1
        else:
            self.counts['provisional_different_global_row_hits'] += 1
        if cycle is None:
            self.counts['provisional_unknown_cycle_hits'] += 1
            return
        # Only a bounded receipt, not a second cache or an execution state.
        key = tuple(context)
        rows = self.pending.setdefault(key, {})
        first, uses = rows.get(row, (int(cycle), 0))
        rows[row] = (min(first, int(cycle)), uses + 1)
        self.pending.move_to_end(key)
        while len(self.pending) > self.max_contexts:
            _, evicted = self.pending.popitem(last=False)
            self.counts['evicted_contexts'] += 1
            self.counts['evicted_lookup_events'] += sum(value[1] for value in evicted.values())

    def commit(self, context, q1_topk, token, *, cycle, promoted):
        key = tuple(context)
        row = tuple(dict.fromkeys(int(t) for t in q1_topk if int(t) >= 0))
        self.counts['final_inputs'] += 1
        if row:
            self.counts['final_inputs_with_q1_row'] += 1
            self.counts['q1_top1_final_matches'] += row[0] == token
            self.counts['q1_topk_final_matches'] += token in row
            self.counts['promoted_final_rows'] += bool(promoted)
        receipts = self.pending.pop(key, {})
        if receipts:
            self.counts['final_inputs_with_precommit_use'] += 1
            self.counts['precommit_lookup_events_final_context'] += sum(r[1] for r in receipts.values())
            match = receipts.get(row)
            if match is not None:
                first, uses = match
                self.counts['precommit_same_q1_row_final_inputs'] += 1
                self.counts['precommit_same_q1_row_lookup_events'] += uses
                self.counts['precommit_top1_final_matches'] += bool(row and row[0] == token)
                if cycle is not None and int(cycle) >= first:
                    lead = int(cycle) - first
                    self.counts['precommit_lead_observations'] += 1
                    self.counts['precommit_lead_cycles'] += lead
                    self.counts['precommit_positive_lead_inputs'] += lead > 0
        accepted = key + (int(token),)
        # Once a final parent rejects, incompatible proposal uses cannot be
        # counted as finally authorized evidence. No hidden/KV is touched.
        stale = [ctx for ctx in self.pending if len(ctx) < len(accepted)
                 or ctx[:len(accepted)] != accepted]
        for ctx in stale:
            discarded = self.pending.pop(ctx)
            self.counts['pruned_offpath_contexts'] += 1
            self.counts['pruned_offpath_lookup_events'] += sum(value[1] for value in discarded.values())

    def metrics(self):
        values = dict(self.counts)
        values['pending_contexts'] = len(self.pending)
        values['host_seconds'] = self.host_seconds
        return {'q1_tree_coverage_update_timing_' + key: value for key, value in values.items()}
