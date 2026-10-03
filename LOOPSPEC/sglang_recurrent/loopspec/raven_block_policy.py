"""Small, model-agnostic policies for Raven's recurrent block continuation."""

from __future__ import annotations

import math
from collections.abc import Callable, Container, MutableMapping, Sequence
from typing import Any


def select_staged_continuation(
    lanes: Sequence[Any], *, index: int, token: int, context: tuple[int, ...],
    stages: int,
) -> Any | None:
    """Choose the furthest live exact-context successor, never a stale cache.

    This is only a scheduling hint. Publication still needs final-token and
    role-wise KV validation. Stable max preserves live lane order on ties.
    """
    return max(
        (lane for lane in lanes
         if lane.index == index and lane.token == token
         and lane.context == context and 0 < lane.stage < stages
         and lane.state is not None),
        key=lambda lane: lane.stage, default=None,
    )


def remaining_pipeline_cycles(stages: int, step_size: int, next_stage: int) -> int:
    """Cycles until final readout when ``next_stage`` is the next core iteration."""
    if stages <= 0 or step_size <= 0 or stages % step_size:
        raise ValueError("stages and step_size must describe a complete schedule")
    if not 0 <= next_stage <= stages:
        raise ValueError("next_stage must be in [0, stages]")
    remaining = stages - next_stage
    return math.ceil(remaining / step_size)


def forecast_block_successor_stage(
    *, stages: int, step_size: int, root_stage: int, block_width: int,
) -> int:
    """Forecast the bonus-input lane, not the last cached node in the block.

    A block of N input nodes commits N predictions including the bonus. Its
    successor therefore lies N ordinary births behind the anchored root.
    This is a scheduling estimate only; token/context/role-KV checks authorize
    actual reuse. Cached q1 states do not grant later-stage progress.
    """
    remaining_pipeline_cycles(stages, step_size, root_stage)
    if block_width < 1:
        raise ValueError("block_width must be positive")
    return max(0, root_stage - block_width * step_size)


def net_cycle_probe_due(skips: int, interval: int) -> bool:
    """Zero disables deliberately negative-yield calibration launches."""
    if skips < 0 or interval < 0:
        raise ValueError("probe counters must be nonnegative")
    return interval > 0 and skips >= interval


def limit_target_block_width(width: int, minimum: int, maximum: int) -> int:
    """Bound only final target work; never pad or extend an accepted q1 path."""
    if width < 1 or minimum < 2:
        raise ValueError("invalid Raven block width or minimum")
    if maximum < 0 or (maximum and maximum < minimum):
        raise ValueError("Raven target cap must be zero or at least the minimum block length")
    return min(width, maximum) if maximum else width


def estimate_net_saved_cycles(
    *,
    stages: int,
    step_size: int,
    block_width: int,
    mean_acceptance_ratio: float,
    continuation_stage: int,
    verification_seconds: float = 0.0,
    cycle_seconds: float = 0.0,
) -> tuple[float, int, float]:
    """Estimate block throughput gain after accounting for the refill tail.

    The acceptance estimate counts the block's anchored root, which is already
    committed by the ordinary pipeline when block verification is consumed.
    Subtract it to estimate only the incremental tokens released by the block.
    Verification cost is converted to cycle units using the observed mean
    ordinary forward-cycle duration.
    """
    if block_width <= 0:
        raise ValueError("block_width must be positive")
    if not 0.0 <= mean_acceptance_ratio <= 1.0:
        raise ValueError("mean_acceptance_ratio must be in [0, 1]")
    if verification_seconds < 0 or cycle_seconds < 0:
        raise ValueError("timings must be nonnegative")

    remaining = remaining_pipeline_cycles(stages, step_size, continuation_stage)
    verification_cycles = (
        verification_seconds / cycle_seconds
        if cycle_seconds > 0
        else 0.0
    )
    expected_block_tokens = max(0.0, block_width * mean_acceptance_ratio - 1.0)
    net_saved = expected_block_tokens - remaining - verification_cycles
    return net_saved, remaining, verification_cycles


def authorize_block_consumption(
    lane: Any,
    lanes: Sequence[Any],
    *,
    enabled: bool,
    minimum_width: int,
    pending_branches: Container[int],
    decisions: MutableMapping[int, bool],
    yield_gate: Any,
    net_cycle_gate: Callable[[Any, Sequence[Any]], bool],
) -> bool:
    """Apply yield and net-cycle gates to prelaunched and fallback blocks."""
    block = getattr(lane, "q1_block", None)
    if not enabled or block is None or len(block.nodes) < minimum_width:
        return True
    if lane.branch in pending_branches:
        return True

    launch = decisions.get(lane.branch)
    if launch is False:
        return False
    if launch is None:
        launch = yield_gate.should_launch(len(block.nodes))
    if launch and not net_cycle_gate(lane, lanes):
        launch = False
    decisions[lane.branch] = launch
    return launch
