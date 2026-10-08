"""Model-free history retrieval anchored at a known nonleaf trie prefix.

No changes to native automaton binary, speculative q1 memory, target execution,
KV ownership, or final commits. The index contains finalized patterns only.
"""
from collections import OrderedDict

from .echo_tree import EchoQ1TwoTierMemory


class AnchoredQ1HistoryMemory(EchoQ1TwoTierMemory):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._history_prefixes = OrderedDict()
        if not self.history_enabled:
            return
        for span in sorted({self.ngram, self.history_span}):
            for start in range(len(self.committed_tokens) - span + 1):
                self._remember(self.committed_tokens[start:start + span])

    def _remember(self, window):
        # Proper prefixes only: selecting a full leaf as the longest border
        # would strand the chain despite a shorter suffix having continuation.
        for length in range(2, len(window)):
            prefix = tuple(window[:length])
            self._history_prefixes[prefix] = None
            self._history_prefixes.move_to_end(prefix)
        while len(self._history_prefixes) > self.max_context_rows:
            self._history_prefixes.popitem(last=False)

    def commit(self, context, q1_topk, next_token, *, cycle=None):
        super().commit(context, q1_topk, next_token, cycle=cycle)
        if self.online_updates and self.history_enabled:
            for span in sorted({self.ngram, self.history_span}):
                if len(self.committed_tokens) >= span:
                    self._remember(self.committed_tokens[-span:])

    def retrieve_history(self, context, budget, is_chain, *, rebuild_links=False, tail_match=False):
        if not self.history_enabled:
            return super().retrieve_history(context, budget, is_chain,
                rebuild_links=rebuild_links, tail_match=tail_match)
        scanned = 0
        for length in range(min(len(context), self.history_span - 1), 1, -1):
            prefix = tuple(context[-length:])
            if prefix not in self._history_prefixes:
                continue
            self.automaton.reset_to_root()
            # For a still-present prefix, this is a root-to-node walk with
            # no failure transition. Root token is supplied by retrieve().
            self.automaton.trans_tokens(prefix[:-1])
            scanned += length - 1
            candidate = self.automaton.retrieve(prefix[-1], budget, is_chain)
            if any(len(path) > 1 for path in candidate.candidates):
                self._history_prefixes.move_to_end(prefix)
                self.history_anchor_hits += 1
                self.history_anchor_prefix_tokens += length
                self.history_scanned_tokens += scanned
                self.history_tail_saved_tokens += max(0, len(context)-1-scanned)
                return candidate
            # Native LRU eviction can make an indexed prefix stale. Try a
            # shorter prefix instead of authorizing or copying any state.
            self.history_anchor_misses += 1
        self.history_scanned_tokens += scanned
        return super().retrieve_history(context, budget, is_chain,
            rebuild_links=rebuild_links, tail_match=tail_match)
