"""CPU-only optional tree admission based on recent final q1 selection.

This is a work-admission heuristic, not an acceptance test. Final verification
and rejection stay authoritative; rejected admission falls back to normal q1.
"""
from collections import deque
import math


class Q1ParentGate:
    def __init__(self, floor, *, window=32, warmup=16, probe_interval=16):
        if (not math.isfinite(floor) or not 0 <= floor <= 1 or window < 1
                or not 1 <= warmup <= window or probe_interval < 1):
            raise ValueError("invalid q1 parent gate configuration")
        self.floor = floor
        self.recent = deque(maxlen=window)
        self.warmup = warmup
        self.probe_interval = probe_interval
        self.skipped = self.probes = self.cooldown_attempts = 0

    def observe(self, accepted):
        self.recent.append(bool(accepted))

    def should_launch(self):
        if len(self.recent) < self.warmup or self.rate >= self.floor:
            self.cooldown_attempts = 0
            return True
        self.cooldown_attempts += 1
        if self.cooldown_attempts % self.probe_interval == 0:
            self.probes += 1
            return True
        self.skipped += 1
        return False

    @property
    def rate(self):
        return sum(self.recent) / len(self.recent) if self.recent else 0.0
