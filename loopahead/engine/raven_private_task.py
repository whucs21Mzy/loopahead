"""Ownership records for a private Raven generation (no CUDA dependency).

Completion installs provisional progress, NOT final token/KV publication.
The controller owns CUDA events, buffers and fail-closed identity checks.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PrivateLaneSnapshot:
    identity: tuple
    cursors: tuple


@dataclass
class PrivateStaircaseTask:
    generation: int
    rows: tuple
    starts: tuple[int, ...]
    stops: tuple[int, ...]
    snapshots: tuple[PrivateLaneSnapshot, ...]
    started: float
    producer_stream: int
    ready: Any
    status: str = "prepared"
    done: Any = None
    work: tuple | None = None
    enqueued_snapshots: tuple[PrivateLaneSnapshot, ...] = ()
    packed_host: Any = None
    packed_indexes: tuple[int, ...] = ()
    # Keep the GPU allocation alive until the asynchronous D2H copy finishes.
    packed_device: Any = None
    deferred_live: tuple | None = None
    result: dict | None = None
    phases: dict[str, float] = field(default_factory=dict)
