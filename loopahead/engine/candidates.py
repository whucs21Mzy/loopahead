"""LOOPAHEAD-style early-bonus drafts for LoopAhead's greedy pipeline.

LOOPAHEAD uses shallow logits to continuously refresh an automaton that supplies
future draft candidates.  A looped transformer does not have an ordinary
layer prefix to branch over, but LoopAhead already exposes shallow recurrent
readouts (q1).  This module turns those q1 logits into a small, per-request
n-gram transition table.  A table hit replaces the next q1 draft; the final
LoopAhead readout still verifies every token, so this never changes committed
greedy output.

The table intentionally stores token IDs only.  Keeping it on the host makes
it independent of SGLang's KV ownership and lets branch pruning stay entirely
inside the existing pipeline.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence


class EarlyBonusAutomaton:
    """Bounded n-gram -> early-logit top-k transition table.

    This is the retrieval portion of LOOPAHEAD's automaton, scoped to exactly one
    request.  Entries learned on speculative paths are allowed: they affect
    only future drafts, and LoopAhead's final verifier remains authoritative.
    """

    def __init__(self, ngram: int, max_breadth: int) -> None:
        if ngram <= 0:
            raise ValueError("draft ngram must be positive")
        if max_breadth <= 0:
            raise ValueError("draft max breadth must be positive")
        self.ngram = ngram
        self.max_breadth = max_breadth
        self._transitions: dict[tuple[int, ...], tuple[int, ...]] = {}
        self._verified: list[int] = []
        self._occurrences: dict[tuple[int, ...], list[int]] = defaultdict(list)
        self._followers: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)
        self._last_followed: dict[tuple[int, ...], dict[int, int]] = defaultdict(dict)

    def _key(self, context: Sequence[int]) -> tuple[int, ...]:
        return tuple(int(token) for token in context[-self.ngram :])

    def observe(self, context: Sequence[int], top_tokens: Iterable[int]) -> None:
        """Store q1's ordered top-k bonus candidates for ``context``."""
        key = self._key(context)
        candidates: list[int] = []
        for token in top_tokens:
            token = int(token)
            if token < 0:
                continue
            if token not in candidates:
                candidates.append(token)
            if len(candidates) == self.max_breadth:
                break
        if candidates:
            self._transitions[key] = tuple(candidates)

    def candidate(self, context: Sequence[int]) -> int | None:
        """Return the best cached bonus candidate, if this context was seen."""
        candidates = self._transitions.get(self._key(context))
        return None if not candidates else candidates[0]

    def seed_verified(self, tokens: Sequence[int]) -> None:
        """Index the prompt and its first verified completion token once."""
        if self._verified:
            raise RuntimeError("verified history was already initialized")
        for token in tokens:
            self._append_verified(int(token))

    def _append_verified(self, token: int) -> None:
        if len(self._verified) >= self.ngram:
            previous_key = self._key(self._verified)
            self._followers[previous_key][token] += 1
            self._last_followed[previous_key][token] = len(self._verified) - 1
        self._verified.append(token)
        if len(self._verified) >= self.ngram:
            key = tuple(self._verified[-self.ngram :])
            self._occurrences[key].append(len(self._verified) - 1)

    def observe_verified(self, context: Sequence[int], token: int) -> None:
        """Extend only the authoritative sequence, never a speculative lane."""
        if not self._verified:
            return
        width = min(self.ngram, len(context), len(self._verified))
        if width and tuple(context[-width:]) != tuple(self._verified[-width:]):
            raise RuntimeError("verified LOOPAHEAD chain diverged from LoopAhead's committed prefix")
        self._append_verified(int(token))

    def history_head_stats(self, context: Sequence[int], token: int) -> tuple[int, int]:
        """Return verified support for token and total successors of this n-gram."""
        counts = self._followers.get(self._key(context))
        return (counts.get(int(token), 0), counts.total()) if counts else (0, 0)

    def chain(self, context: Sequence[int], depth: int) -> tuple[int, ...]:
        """Return one history continuation, extended with q1 bonus top-1 links.

        The search is stateless: a speculative branch never mutates a global
        automaton cursor. A caller must carry the unused suffix on its own lane.
        """
        return self.chain_with_sources(context, depth)[0]

    def chain_with_sources(
        self,
        context: Sequence[int],
        depth: int,
        *,
        min_history_support: int = 1,
        min_history_agreement: float = 0.0,
    ) -> tuple[tuple[int, ...], tuple[str, ...]]:
        """Return a chain and aligned per-token ``history``/``bonus`` labels.

        If the most frequent verified history successor is unsupported, start
        from the q1 bonus transition of the original context instead.
        """
        if depth <= 0 or len(context) < self.ngram:
            return (), ()
        key = self._key(context)
        result: list[int] = []
        sources: list[str] = []
        best_end = -1
        best_length = 0
        followers = self._followers.get(key)
        if followers:
            # Prefer the most frequently verified successor, breaking ties by
            # its most recent occurrence. Chain length is no longer the rank.
            head = max(
                followers,
                key=lambda token: (followers[token], self._last_followed[key][token]),
            )
            support, total = followers[head], followers.total()
            if support >= min_history_support and support / total >= min_history_agreement:
                best_end = self._last_followed[key][head]
                best_length = min(depth, len(self._verified) - best_end - 1)
        if best_end >= 0:
            result.extend(self._verified[best_end + 1 : best_end + 1 + best_length])
            sources.extend(["history"] * best_length)
        expanded = list(context[-self.ngram :]) + result
        while len(result) < depth:
            next_tokens = self._transitions.get(self._key(expanded))
            if not next_tokens:
                break
            token = next_tokens[0]
            result.append(token)
            sources.append("bonus")
            expanded.append(token)
        return tuple(result), tuple(sources)

    def __len__(self) -> int:
        return len(self._transitions)
