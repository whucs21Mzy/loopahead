"""Rolling budgets must not turn speculative progress into authorization."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from sglang_recurrent.loopspec.pipeline import PipelineLane, PipelineResult, PipelineSchedule, continue_pipelined
from sglang_recurrent.loopspec.raven_staircase import PrivateRow, RavenPrivateStaircase


class RollingTargetsTest(unittest.TestCase):
    def controller(self, stages=32, stride=2, second=8, cycles=6):
        cache = RavenPrivateStaircase.__new__(RavenPrivateStaircase)
        cache.rolling_targets = True
        cache.rolling_anchor = None
        cache.cycles = cycles
        cache.executor = NS(schedule=PipelineSchedule(stages, stride, second),
                            metrics={"pipeline_cycles": 61})
        cache.rows = {}
        cache.async_goals = {}
        cache.async_counts = dict.fromkeys(("rolling_replans", "rolling_goal_rows",
                                          "rolling_goal_stages", "rolling_capacity_deferred"), 0)
        return cache

    def chain(self, cache, starts, goals, first=55):
        lanes, context = [], (99,)
        for offset, (start, goal) in enumerate(zip(starts, goals, strict=True)):
            branch = first + offset
            context += (branch,)
            lane = PipelineLane(stage=start, index=branch, token=branch, branch=branch,
                                parent_branch=branch - 1, state=branch, context=context)
            cache.rows[branch] = PrivateRow(
                lane, -branch, -(branch - 1), start, branch, branch,
                published=offset == 0, signature=(branch, branch, context))
            cache.async_goals[branch] = goal
            lanes.append(lane)
        return lanes

    def test_final_frontier_rolls_old_ceiling_without_mutating_state_or_progress(self):
        cache = self.controller()
        lanes = self.chain(cache, (30, 28, 26, 20, 18), (30, 28, 26, 24, 22))
        # The first parent just passed final; existing strict publish selected 56.
        cache.rows[56].published = True
        before = [(lane.stage, lane.state, lane.context) for lane in lanes]
        pending = object()
        cache.async_job = pending
        with patch.object(cache, "_consume_async", side_effect=AssertionError("no GPU fence for budgets")):
            result = cache.roll_targets(lanes[1:], 56, lanes[1].context)
        self.assertEqual(result["new_goals"], [30, 28, 26, 24])
        self.assertEqual(cache.async_goals[58], 26)  # Previously frozen at 24.
        self.assertEqual(cache.async_counts["rolling_goal_rows"], 4)
        self.assertEqual(before, [(lane.stage, lane.state, lane.context) for lane in lanes])
        self.assertIs(cache.async_job, pending)
        self.assertFalse(cache.rows[58].published)
        self.assertIsNone(cache.roll_targets(lanes[1:], 56, lanes[1].context))

    def test_each_authorized_parent_releases_one_more_stride_of_ceiling(self):
        cache = self.controller()
        lanes = self.chain(cache, (28, 26, 20), (28, 26, 24), first=56)
        self.assertEqual(cache.roll_targets(lanes, 56, lanes[0].context)["new_goals"], [30, 28, 26])
        cache.rows[57].published = True
        cache.roll_targets(lanes[1:], 57, lanes[1].context)
        self.assertEqual(cache.async_goals[58], 28)
        cache.rows[58].published = True
        cache.roll_targets(lanes[2:], 58, lanes[2].context)
        self.assertEqual(cache.async_goals[58], 30)

    def test_general_schedule_and_no_goal_regression(self):
        for stages, stride, second in ((32, 2, 8), (24, 3, 4), (8, 2, 2)):
            with self.subTest(stages=stages):
                cache = self.controller(stages, stride, second)
                lanes = self.chain(cache, (stages - 2 * stride, stride),
                                   (stages - stride, stride))
                old = dict(cache.async_goals)
                result = cache.roll_targets(lanes, 55, lanes[0].context)
                self.assertTrue(all(value % stride == 0 for value in result["new_goals"]))
                self.assertTrue(all(old[branch] <= goal < stages for branch, goal in cache.async_goals.items()))
                self.assertEqual(cache.async_goals[55], stages - stride)

    def test_same_index_pruning_q1_match_and_wrong_context_are_not_final(self):
        cache = self.controller()
        lanes = self.chain(cache, (24, 20), (26, 24))
        original = dict(cache.async_goals)
        cache.rows[55].published = False
        self.assertIsNone(cache.roll_targets(lanes, 55, lanes[0].context))
        cache.rows[55].published = True
        self.assertIsNone(cache.roll_targets(lanes, 54, lanes[0].context))
        self.assertIsNone(cache.roll_targets(lanes, 55, (98, 55)))
        self.assertIsNone(cache.roll_targets(lanes, 55, lanes[0].context + (55,)))
        lanes[0].token = 123  # Stale identity even when context happens to match.
        self.assertIsNone(cache.roll_targets(lanes, 55, lanes[0].context))
        self.assertEqual(cache.async_goals, original)

    def test_disabled_is_exact_noop_and_stage_zero_is_not_consumed(self):
        cache = self.controller()
        lanes = self.chain(cache, (24, 0), (26, 24))
        cache.rolling_targets = False
        self.assertIsNone(cache.roll_targets(lanes, 55, lanes[0].context))
        cache.rolling_targets = True
        result = cache.roll_targets(lanes, 55, lanes[0].context)
        self.assertEqual(result["branches"], [55])
        self.assertEqual(cache.async_goals[56], 24)
        self.assertEqual(lanes[1].stage, 0)

    def test_untracked_or_wrong_context_descendants_never_acquire_a_budget(self):
        cache = self.controller()
        lanes = self.chain(cache, (28, 22, 18), (28, 26, 24))
        lanes[1].context = (98, 55, 56)
        self.assertEqual(cache.roll_targets(lanes, 55, lanes[0].context)["branches"], [55])
        self.assertEqual(cache.async_goals[57], 24)
        cache.rolling_anchor = None
        lanes[1].context = lanes[0].context + (56,)
        del cache.async_goals[56]
        self.assertEqual(cache.roll_targets(lanes, 55, lanes[0].context)["branches"], [55])
        self.assertNotIn(56, cache.async_goals)

    def test_q2_capacity_defers_replan_and_retries_same_frontier(self):
        cache = self.controller()
        lanes = self.chain(cache, (24, 14), (26, 14))
        cache.executor.schedule = NS(stages=32, step_size=2, second_stage=15, max_rows=2)
        original = dict(cache.async_goals)
        self.assertIsNone(cache.roll_targets(lanes, 55, lanes[0].context))
        self.assertEqual(cache.async_goals, original)
        self.assertIsNone(cache.rolling_anchor)
        self.assertEqual(cache.async_counts["rolling_capacity_deferred"], 1)
        cache.executor.schedule.max_rows = 3
        result = cache.roll_targets(lanes, 55, lanes[0].context)
        self.assertEqual(result["new_goals"], [30, 26])
        self.assertIsNone(lanes[1].second_token)  # Planning never emits a q2 result.

    def test_no_refresh_on_unchanged_frontier_or_older_frontier(self):
        cache = self.controller()
        lanes = self.chain(cache, (26, 20), (28, 24))
        cache.roll_targets(lanes, 55, lanes[0].context)
        lanes[0].stage = 28
        self.assertIsNone(cache.roll_targets(lanes, 55, lanes[0].context))
        cache.rows[56].published = True
        cache.roll_targets(lanes[1:], 56, lanes[1].context)
        critical_anchor = cache.critical_anchor
        old = dict(cache.async_goals)
        self.assertIsNone(cache.roll_targets(lanes, 55, lanes[0].context))
        self.assertEqual(cache.async_goals, old)
        self.assertEqual(cache.critical_anchor, critical_anchor)

    def test_launch_still_checks_live_parent_even_after_goal_is_raised(self):
        cache = self.controller()
        lanes = self.chain(cache, (26, 26), (28, 26))
        cache.roll_targets(lanes, 55, lanes[0].context)
        cache.async_k = True
        cache.async_last_cycle = -1
        cache.async_job = None
        cache.async_counts.update(jobs=0, rows=0, q2_deferred=0)
        cache.core_rows = cache.launches = cache.advance_stages = 0
        cache.graph = NS(raven_private_decode=NS(max_width=8))
        cache.executor.raven_block_target_core_rows = 0
        cache.executor.raven_block_target_core_launches = 0
        cache.executor.raven_block_target_post_rows = 0
        cache._collect_async = lambda: None
        calls = []
        def enqueue(rows, starts, stops, **kwargs):
            calls.append([row.logical.branch for row in rows])
            return dict(rows=rows, work=(None, None, [], 2 * len(rows), 1, 0))
        cache._enqueue_private_decode = enqueue
        self.assertTrue(cache.launch_async_step(lanes))
        self.assertEqual(calls, [[55]])  # Child's core26 KV is not ready on parent.
        self.assertEqual(lanes[1].stage, 26)

    def test_pipeline_supplies_full_committed_context_before_private_launch(self):
        class Executor:
            schedule = PipelineSchedule(8, 2, 2)
            def __init__(self):
                self.calls = []
            def forward(self, lanes):
                return [PipelineResult(state=lane.token, prediction=lane.token + 1,
                                       proposed=lane.stage == 0,
                                       accepted_stage=self.schedule.proposal_stage
                                       if lane.stage + 2 == 8 else None) for lane in lanes]
            def should_stop(self, output):
                return False
            def retain_branches(self, lanes, accepted_stage=None):
                pass
            def roll_raven_private_targets(self, lanes, index, context):
                roots = [lane for lane in lanes if lane.index == index]
                self.assert_root = any(lane.context == context for lane in roots)
                self.calls.append((index, context, self.assert_root))
            def prelaunch_raven_private_step(self, lanes):
                assert self.assert_root
        executor = Executor()
        output = continue_pipelined(1, 6, executor, initial_context=(99,))
        self.assertEqual(output, [1, 2, 3, 4, 5, 6])
        self.assertTrue(executor.calls)
        for index, context, matched in executor.calls:
            self.assertEqual(context, (99, *output[:index]))
            self.assertTrue(matched)


if __name__ == "__main__":
    unittest.main()
