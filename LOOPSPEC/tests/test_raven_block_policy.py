import unittest
from types import SimpleNamespace

from sglang_recurrent.loopspec.raven_block_policy import (
    estimate_net_saved_cycles,
    remaining_pipeline_cycles,
    select_staged_continuation,
    limit_target_block_width,
    forecast_block_successor_stage,
    net_cycle_probe_due,
)


class RavenBlockPolicyTest(unittest.TestCase):
    def test_forecast_is_bonus_input_not_last_block_node(self):
        for stages, stride, stage, width, expected in (
            (32, 1, 31, 6, 25), (32, 2, 30, 6, 18),
            (16, 4, 12, 2, 4), (64, 2, 62, 14, 34),
            (8, 1, 2, 6, 0),
        ):
            self.assertEqual(forecast_block_successor_stage(
                stages=stages, step_size=stride, root_stage=stage,
                block_width=width), expected)

    def test_negative_yield_probes_can_be_disabled_without_disabling_blocks(self):
        self.assertFalse(net_cycle_probe_due(100, 0))
        self.assertFalse(net_cycle_probe_due(7, 8))
        self.assertTrue(net_cycle_probe_due(8, 8))
        with self.assertRaises(ValueError):
            net_cycle_probe_due(0, -1)
    def test_target_cap_preserves_q1_suffix_and_rebases_bonus_boundary(self):
        accepted = tuple(range(8))
        width = limit_target_block_width(6, minimum=5, maximum=5)
        self.assertEqual(accepted[:width], (0, 1, 2, 3, 4))
        self.assertEqual(accepted[width:width + 2], (5, 6))
        self.assertEqual(accepted[1:], (1, 2, 3, 4, 5, 6, 7))
        self.assertEqual(limit_target_block_width(3, 5, 5), 3)
        self.assertEqual(limit_target_block_width(14, 6, 0), 14)
        with self.assertRaises(ValueError):
            limit_target_block_width(6, 5, 4)

    def test_live_successor_selection_uses_highest_stage_and_full_context(self):
        def lane(stage, **changes):
            values = dict(index=12, token=7, context=(3, 5, 7), state=2,
                          stage=stage)
            values.update(changes)
            return SimpleNamespace(**values)

        first = lane(20)
        best = lane(24)
        candidates = [first, lane(28, context=(4, 5, 7)), best,
                      lane(30, token=8), lane(30, state=None), lane(32)]
        self.assertIs(select_staged_continuation(
            candidates, index=12, token=7, context=(3, 5, 7), stages=32,
        ), best)
        self.assertIsNone(select_staged_continuation(
            [], index=12, token=7, context=(3, 5, 7), stages=32,
        ))

    def test_remaining_cycles_supports_arbitrary_loop_count_and_stride(self):
        self.assertEqual(remaining_pipeline_cycles(32, 2, 20), 6)
        self.assertEqual(remaining_pipeline_cycles(16, 4, 5), 3)
        self.assertEqual(remaining_pipeline_cycles(10, 2, 8), 1)

    def test_six_token_block_does_not_launch_when_tail_already_costs_six_cycles(self):
        net, remaining, verify = estimate_net_saved_cycles(
            stages=32,
            step_size=2,
            block_width=6,
            mean_acceptance_ratio=1.0,
            continuation_stage=20,
        )
        self.assertEqual(remaining, 6)
        self.assertEqual(verify, 0.0)
        self.assertEqual(net, -1.0)

    def test_larger_lead_can_pay_for_refill_and_verification(self):
        net, remaining, verify = estimate_net_saved_cycles(
            stages=32,
            step_size=2,
            block_width=14,
            mean_acceptance_ratio=0.9,
            continuation_stage=24,
            verification_seconds=0.004,
            cycle_seconds=0.001,
        )
        self.assertEqual(remaining, 4)
        self.assertEqual(verify, 4.0)
        self.assertAlmostEqual(net, 3.6)

    def test_verification_cost_turns_zero_cycle_gain_into_a_skip(self):
        net, _, verify = estimate_net_saved_cycles(
            stages=32,
            step_size=2,
            block_width=6,
            mean_acceptance_ratio=1.0,
            continuation_stage=20,
            verification_seconds=0.002,
            cycle_seconds=0.001,
        )
        self.assertEqual(verify, 2.0)
        self.assertEqual(net, -3.0)

    def test_incremental_block_yield_excludes_already_committed_anchor(self):
        net, remaining, verify = estimate_net_saved_cycles(
            stages=32,
            step_size=2,
            block_width=6,
            mean_acceptance_ratio=1.0 / 6.0,
            continuation_stage=24,
        )
        self.assertEqual(remaining, 4)
        self.assertEqual(verify, 0.0)
        self.assertEqual(net, -4.0)


if __name__ == "__main__":
    unittest.main()
