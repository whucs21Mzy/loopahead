import pytest
from sglang_recurrent.loopspec.q1_parent_gate import Q1ParentGate


def test_warmup_cooldown_and_final_only_recovery():
    gate = Q1ParentGate(.65, window=4, warmup=2, probe_interval=3)
    assert gate.should_launch()
    gate.observe(False)
    assert gate.should_launch()
    gate.observe(False)
    assert not gate.should_launch()
    assert not gate.should_launch()
    assert gate.should_launch()
    assert (gate.skipped, gate.probes) == (2, 1)
    # Ordinary final observations continue even when no tree was launched.
    for _ in range(4):
        gate.observe(True)
    assert gate.rate == 1
    assert gate.should_launch()
    assert gate.cooldown_attempts == 0


@pytest.mark.parametrize("floor", [-.1, 1.1, float("nan"), float("inf")])
def test_invalid_floor(floor):
    with pytest.raises(ValueError):
        Q1ParentGate(floor)


def test_zero_floor_does_not_suppress_trees():
    gate = Q1ParentGate(0)
    for _ in range(32):
        gate.observe(False)
    assert gate.should_launch()
