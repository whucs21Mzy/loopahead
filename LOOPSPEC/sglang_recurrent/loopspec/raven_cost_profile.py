"""Startup-only Raven schedules; never switch a live request's KV schedule."""


def raven_cost_schedule(stages: int, profile: str) -> tuple[int, int | None]:
    """Return K and absolute q2 depth D without changing target recurrence S.

    S32 wide (1,16) and short (2,8) are measured configurations. Other S use
    a valid proportional heuristic, not a claim of measured optimality.
    Tiny schedules without an intermediate readout keep full final only.
    """
    if stages < 2 or profile not in ("wide", "short"):
        raise ValueError("expected S>=2 and a wide/short profile")
    if profile == "wide":
        return 1, max(2, stages // 2) if stages > 2 else None
    stride = 2 if stages >= 6 and stages % 2 == 0 else 1
    depth = max(2 * stride, ((stages // 4 + stride - 1) // stride) * stride)
    return stride, depth if depth < stages else None
