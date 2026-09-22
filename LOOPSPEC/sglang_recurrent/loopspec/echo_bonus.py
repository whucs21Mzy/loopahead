"""ECHO-style early-bonus drafts for LoopSpec's greedy pipeline.

ECHO uses shallow logits to continuously refresh an automaton that supplies
future draft candidates.  A looped transformer does not have an ordinary
layer prefix to branch over, but LoopSpec already exposes shallow recurrent
readouts (q1).  This module turns those q1 logits into a small, per-request
n-gram transition table.  A table hit replaces the next q1 draft; the final
LoopSpec readout still verifies every token, so this never changes committed
greedy output.

The table intentionally stores token IDs only.  Keeping it on the host makes
it independent of SGLang's KV ownership and lets branch pruning stay entirely
inside the existing pipeline.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence


class EarlyBonusAutomaton:
    """Bounded n-gram -> early-logit top-k transition table.

    This is the retrieval portion of ECHO's automaton, scoped to exactly one
    request.  Entries learned on speculative paths are allowed: they affect
    only future drafts, and LoopSpec's final verifier remains authoritative.
    """

    def __init__(self, ngram: int, max_breadth: int) -> None:
        if ngram <= 0:
            raise ValueError("echo ngram must be positive")
        if max_breadth <= 0:
            raise ValueError("echo max breadth must be positive")
        self.ngram = ngram
        self.max_breadth = max_breadth
        self._transitions: dict[tuple[int, ...], tuple[int, ...]] = {}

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

    def __len__(self) -> int:
        return len(self._transitions)
