"""CPU-only admission for a proposed bonus continuation.

Candidate extent is not model acceptance or final authorization. The purpose
of this gate is to avoid an extra forward when retrieval offers no useful
continuation beyond the known bonus input. It does not change tree contents,
the graph budget, or any final/KV dependency checks.
"""

from typing import Protocol, Sequence


class CandidateTree(Protocol):
    paths: Sequence[Sequence[int]]


def bonus_candidate_path_length(
    tree: CandidateTree, *, max_accept: int | None = None,
) -> int:
    """Count the longest proposed input path, including its bonus root.

    Read actual CPU retrieval paths, never total graph rows or sibling count.
    ``tree`` is expected to have passed the ordinary tree-shape validation.
    The optional acceptance limit reflects remaining output/reserved capacity;
    candidates outside that limit cannot justify issuing the forward.
    """
    if max_accept is not None and max_accept < 0:
        raise ValueError("bonus maximum accepted inputs must be nonnegative")
    length = max((len(path) for path in tree.paths), default=0)
    return length if max_accept is None else min(length, max_accept)


def bonus_candidate_admitted(
    tree: CandidateTree, min_path: int = 1, *, max_accept: int | None = None,
) -> bool:
    """Admit only a candidate with at least ``min_path`` consecutive inputs.

    A threshold of one preserves the former singleton-probe behavior. Two
    requires at least one proposed descendant beyond the known bonus input.
    This is a scheduling heuristic only: even a long candidate can be rejected
    by q1, its ancestor can disappear, and full final verification still applies.
    """
    if min_path < 1:
        raise ValueError("bonus minimum candidate path must be positive")
    return bonus_candidate_path_length(tree, max_accept=max_accept) >= min_path
