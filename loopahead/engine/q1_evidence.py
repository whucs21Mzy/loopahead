"""Proposal provenance only: matching logits keys never authorize KV reuse."""
from dataclasses import dataclass


class Q1ContextRow(tuple):
    """A backwards-compatible overlay triple retaining its computed context.

    Consumers still unpack (bounded_key, topk, available_cycle). The complete
    retained lane context is metadata, not a different attention/KV key.
    Plain legacy triples remain valid but cannot certify complete context.
    """
    def __new__(cls, key, row, available_cycle, context):
        result = tuple.__new__(cls, (key, row, available_cycle))
        object.__setattr__(result, "_context", tuple(context))
        return result

    @property
    def context(self):
        return self._context

    def __setattr__(self, name, value):
        raise AttributeError("q1 context provenance is immutable")

    def __reduce__(self):
        return type(self), (*self, self.context)


@dataclass(frozen=True, slots=True)
class Q1TopKEvidence:
    row: tuple[int, ...] | None
    source: str | None
    matched_tokens: int = 0
    scope: str = "none"

    @property
    def kind(self):
        if self.scope != "suffix":
            return self.scope
        if self.matched_tokens < 1:
            return "suffix_unknown"
        return "suffix_one" if self.matched_tokens == 1 else "suffix_long"

    @property
    def priority(self):
        return {"full_context": 0, "context_key": 1, "suffix_long": 2,
                "history": 3, "suffix_one": 4, "suffix_unknown": 5,
                "none": 5}[self.kind]


def proposal_result(row, source, *, evidence=False, matched_tokens=0,
                    scope="none"):
    if not evidence:
        return row, source
    return Q1TopKEvidence(tuple(row) if row else None, source,
                         matched_tokens if row else 0, scope if row else "none")
