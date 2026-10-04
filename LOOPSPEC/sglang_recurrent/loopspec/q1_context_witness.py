"""Bounded, CPU-only retrieval from already-read, full-source-context q1 rows.

An ancestor's logits are only an approximate proposal for a NEW input, even
when its suffix matches. They never certify that input's hidden/KV or FINAL.
Keep multiple source contexts instead of overwriting one row per suffix.
"""
from collections import Counter, OrderedDict
from dataclasses import dataclass

from .q1_evidence import Q1TopKEvidence


def compatible(left, right):
    """Same retained-context origin; either is a prefix of the other."""
    width = min(len(left), len(right))
    return left[:width] == right[:width]


def fingerprint(context):
    tail = context[-16:]
    return frozenset(tail), frozenset(zip(tail, tail[1:]))


@dataclass(frozen=True, slots=True)
class WitnessRow:
    topk: tuple[int, ...]
    available_cycle: int
    source: str
    words: frozenset
    pairs: frozenset


class Q1ContextWitness:
    MODES = frozenset({'off', 'shadow', 'context', 'mix', 'repair'})
    SOURCES = frozenset({'ordinary', 'cached', 'tree', 'bonus'})

    def __init__(self, mode, *, max_rows=512, per_token=24, max_receipts=1024):
        if mode not in self.MODES - {'off'} or min(max_rows, per_token, max_receipts) < 1:
            raise ValueError('invalid q1 context witness policy/capacity')
        self.mode = mode
        self.max_rows, self.per_token, self.max_receipts = max_rows, per_token, max_receipts
        self.rows, self.buckets, self.receipts = OrderedDict(), {}, {}
        # Only not-yet-final inputs can be invalidated by the next commit.
        # Avoid even iterating/hash-looking-up long, already final tuple keys.
        self.pending_contexts = {}
        self.counts = Counter()
        self.context_origin = self.position_origin = None
        self.committed_context = ()

    def _remove(self, context):
        del self.rows[context]
        self.pending_contexts.pop(context, None)
        bucket = self.buckets[context[-1]]
        del bucket[context]
        if not bucket:
            del self.buckets[context[-1]]

    def publish(self, context, topk, prediction, *, input_index, position,
                source, available_cycle):
        """No new readback: prediction is native argmax, NOT top-k tie order."""
        context, prediction = tuple(context), int(prediction)
        values = tuple(dict.fromkeys(int(t) for t in topk if int(t) >= 0))
        if (not context or prediction < 0 or input_index < 1 or position < 0
                or source not in self.SOURCES or available_cycle < 0):
            raise ValueError('invalid q1 witness input/source/timing')
        origin, position_origin = input_index - len(context), position - input_index
        if (self.context_origin is not None and origin != self.context_origin
                or self.position_origin is not None and position_origin != self.position_origin):
            raise ValueError('q1 witness context origin/absolute position changed')
        if not compatible(context, self.committed_context):
            self.counts['rejected_committed_prefix'] += 1
            return False
        self.context_origin, self.position_origin = origin, position_origin
        # Assess the frozen PRE-verification query before inserting this row.
        receipt = self.receipts.pop(context, None)
        if receipt is not None:
            self.counts['compared'] += 1
            baseline = receipt[0]
            for label, row in zip(('baseline', 'context', 'mix', 'repair'), receipt, strict=True):
                top1, topk_hit = bool(row and row[0] == prediction), prediction in row
                self.counts[label + '_top1'] += top1
                self.counts[label + '_topk'] += topk_hit
                self.counts[label + '_top3'] += prediction in row[:3]
                if label != 'baseline':
                    self.counts[label + '_gain_top1'] += top1 and not (baseline and baseline[0] == prediction)
                    self.counts[label + '_loss_top1'] += bool(baseline and baseline[0] == prediction) and not top1
                    self.counts[label + '_gain_topk'] += topk_hit and prediction not in baseline
                    self.counts[label + '_loss_topk'] += prediction in baseline and not topk_hit
        if not values:
            return False
        # Preserve the readback's width. Native argmax can differ from topk[0]
        # under tied BF16 logits; this changes only this optional proposal row.
        row = tuple(dict.fromkeys((prediction, *values)))[:len(values)]
        self.counts['publications'] += 1
        self.counts['published_' + source] += 1
        old = self.rows.get(context)
        if old is not None and old.topk == row and old.available_cycle <= available_cycle:
            self.counts['duplicates'] += 1
            return False
        words, pairs = fingerprint(context)
        self.rows[context] = WitnessRow(row, available_cycle, source, words, pairs)
        self.rows.move_to_end(context)
        if len(context) > len(self.committed_context):
            self.pending_contexts[context] = None
        bucket = self.buckets.setdefault(context[-1], OrderedDict())
        bucket[context] = None
        bucket.move_to_end(context)
        while len(bucket) > self.per_token:
            self._remove(next(iter(bucket)))
            self.counts['evicted'] += 1
        while len(self.rows) > self.max_rows:
            self._remove(next(iter(self.rows)))
            self.counts['evicted'] += 1
        return True

    def choose(self, context, baseline, *, cycle=None, record=True, mode=None):
        """Rank compatible source contexts; expose exact/approximate provenance."""
        if mode is not None and (record or mode not in self.MODES - {'off'}):
            raise ValueError('witness policy overrides are read-only diagnostics')
        mode = self.mode if mode is None else mode
        context = tuple(context)
        if (not context or baseline.scope == 'full_context'
                or not compatible(context, self.committed_context)):
            return baseline
        if record:
            self.counts['queries'] += 1
        words, pairs = fingerprint(context)
        candidates = []
        for source_context in self.buckets.get(context[-1], ()):
            row = self.rows[source_context]
            # An unchosen sibling is not an ancestor; never mix its logits in.
            if len(source_context) > len(context) or context[:len(source_context)] != source_context:
                if record:
                    self.counts['nonancestor_skips'] += 1
                continue
            if cycle is not None and row.available_cycle > cycle:
                if record:
                    self.counts['delayed_skips'] += 1
                continue
            if source_context == context:
                if record:
                    self.counts['exact_hits'] += 1
                # This input really was computed before the query. No shadow
                # score: assessing it again would leak an already known label.
                return (baseline if mode == 'shadow' else
                    Q1TopKEvidence(row.topk, 'witness', len(context), 'full_context'))
            matched = 0
            for left, right in zip(reversed(context[-32:]), reversed(source_context[-32:])):
                if left != right:
                    break
                matched += 1
            # Preserve more specific existing evidence. At equal suffix span,
            # prefer local lexical context, then recency among real ancestors.
            if baseline.row and matched < baseline.matched_tokens:
                continue
            score = (matched, len(pairs & row.pairs), len(words & row.words), len(source_context))
            candidates.append((score, row))
        if not candidates:
            if record:
                self.counts['misses'] += 1
            return baseline
        candidates.sort(key=lambda item: item[0], reverse=True)
        (score, best), *rest = candidates
        # Alternative native top1s only from equally specific suffix matches.
        alternatives = [row.topk[0] for other, row in rest if other[0] == score[0]]
        mixed = tuple(dict.fromkeys((best.topk[0], *alternatives, *best.topk[1:])))[:len(best.topk)]
        # Do not evict the old main spine or its first repair edge. Spend at
        # most one lower-ranked slot on a genuinely absent source-native token.
        repair = baseline.row or best.topk
        missing = next((token for token in (best.topk[0], *alternatives)
                        if token not in repair), None)
        if missing is not None and len(repair) > 2:
            repair = (*repair[:2], missing, *repair[2:])[:len(repair)]
        proposal = {'mix': mixed, 'repair': repair}.get(mode, best.topk)
        if record:
            self.counts['suffix_hits'] += 1
            self.counts['suffix_one_hits' if score[0] == 1 else 'suffix_long_hits'] += 1
            self.counts['matched_tokens'] += score[0]
            self.counts['candidate_sources'] += len(candidates)
            self.counts['context_changed'] += best.topk != baseline.row
            self.counts['mix_changed'] += mixed != baseline.row
            self.counts['repair_changed'] += repair != baseline.row
            # One assessment per queried, genuinely uncomputed full input.
            self.receipts.setdefault(context, (baseline.row or (), best.topk, mixed, repair))
            while len(self.receipts) > self.max_receipts:
                self.receipts.pop(next(iter(self.receipts)))
                self.counts['receipt_evicted'] += 1
        matched = (min(score[0], baseline.matched_tokens)
                   if mode == 'repair' and baseline.row else score[0])
        return (baseline if mode == 'shadow' or mode == 'repair' and proposal == baseline.row
                else Q1TopKEvidence(proposal, 'witness', matched, 'suffix'))

    def prune(self, committed_context):
        committed = tuple(committed_context)
        if (not committed or len(committed) < len(self.committed_context)
                or not compatible(committed, self.committed_context)):
            raise ValueError('q1 witness committed context is not monotone')
        previous_length = len(self.committed_context)
        self.committed_context = committed
        # Unlike the exact future-input cache, keep consumed ancestor rows.
        # All stored rows were checked against the previous committed prefix
        # on publication/pruning. Compare ONLY its newly authorized suffix;
        # rescanning every ancestor's complete prefix becomes quadratic in
        # generated length. Multi-token commits still check the entire delta.
        def changed_branch(context):
            end = min(len(context), len(committed))
            return end > previous_length and context[previous_length:end] != committed[previous_length:end]
        stale = [context for context in self.pending_contexts if changed_branch(context)]
        for context in stale:
            self._remove(context)
        self.counts['pruned'] += len(stale)
        consumed = [context for context in self.pending_contexts if len(context) <= len(committed)]
        for context in consumed:
            del self.pending_contexts[context]
        stale_receipts = [context for context in self.receipts
            if len(context) < len(committed) or changed_branch(context)]
        for context in stale_receipts:
            del self.receipts[context]
        self.counts['receipt_pruned'] += len(stale_receipts)

    def metrics(self):
        return {'q1_tree_coverage_witness_' + key: value for key, value in
            dict(self.counts, retained_rows=len(self.rows), pending_rows=len(self.pending_contexts),
                 pending_receipts=len(self.receipts)).items()}
