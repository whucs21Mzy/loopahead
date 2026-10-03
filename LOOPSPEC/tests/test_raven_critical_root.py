import random
import unittest
from types import SimpleNamespace as NS

from sglang_recurrent.loopspec.pipeline import PipelineLane
from sglang_recurrent.loopspec.raven_critical_root import (
    find_critical_corridor, minimal_deadline_batch, ordinary_chain_finish,
    accelerated_root_finish, minimal_horizon_batch, wavefront_projection, minimal_wavefront_batch,
    close_wavefront_gap,
    critical_goal_limit, CriticalCorridor,
)
from sglang_recurrent.loopspec.raven_staircase import (
    RavenPrivateStaircase, PrivateRow, private_decode_parent_indexes, staircase_decode_batches,
)


class CriticalRootTest(unittest.TestCase):
    def lanes(self):
        context, lanes = (99,), []
        for index, stage in enumerate((26, 24, 22, 16, 14, 12, 10), 55):
            context += (index,)
            lanes.append(PipelineLane(stage=stage, index=index, token=index, branch=index,
                                      parent_branch=index - 1, state=index, context=context))
        lanes[3].q1_block = NS(nodes=(1,) * 5)
        lanes[6].q1_block = NS(nodes=(1,) * 5)
        return lanes

    def test_nearest_root_and_exact_ancestry_not_index_only(self):
        lanes = self.lanes()
        tracked = {lane.branch for lane in lanes}
        focus = find_critical_corridor(lanes, lanes[0], tracked, 5, 2)
        self.assertEqual([lane.index for lane in focus.chain], [55, 56, 57, 58])
        self.assertEqual([lane.index for lane in focus.guards], [59, 60])
        sibling = PipelineLane(stage=28, index=56, token=777, branch=999,
                               parent_branch=55, state=1, context=lanes[0].context + (777,),
                               q1_block=NS(nodes=(1,) * 5))
        # A real earlier sibling block is eligible; unrelated matching-index cache is not.
        self.assertIs(find_critical_corridor([*lanes, sibling], lanes[0], tracked | {999}, 5).root, sibling)
        sibling.context = (99, 777)
        self.assertIs(find_critical_corridor([*lanes, sibling], lanes[0], tracked | {999}, 5).root, lanes[3])

    def test_missing_parent_stage_zero_and_untracked_path_do_not_get_corridor(self):
        lanes = self.lanes()
        tracked = {lane.branch for lane in lanes}
        self.assertIsNone(find_critical_corridor(lanes, lanes[0], tracked - {56}, 5))
        lanes[1].stage = 0
        self.assertIsNone(find_critical_corridor(lanes, lanes[0], tracked, 5))
        lanes[1].stage = 24
        lanes[1].parent_branch = 900
        self.assertIsNone(find_critical_corridor(lanes, lanes[0], tracked, 5))

    def test_short_blocks_are_not_false_critical_roots(self):
        lanes = self.lanes()
        lanes[3].q1_block = NS(nodes=(1,) * 3)
        focus = find_critical_corridor(lanes, lanes[0], {lane.branch for lane in lanes}, 5)
        self.assertIs(focus.root, lanes[6])

    def test_finish_includes_parent_final_not_just_remaining_core(self):
        self.assertEqual(ordinary_chain_finish((30, 28, 26, 24), 32, 2), (1, 2, 3, 4))
        self.assertEqual(ordinary_chain_finish((26, 24, 22, 16), 32, 2), (3, 4, 5, 8))
        self.assertEqual(ordinary_chain_finish((21, 18, 9), 24, 3), (1, 2, 5))

    def test_deadline_keeps_root_only_when_ancestors_have_slack(self):
        chosen, before, after = minimal_deadline_batch((26, 24, 22, 16), (0, 1, 2, 3), 32, 2)
        self.assertEqual((chosen, before, after), ((3,), 8, 7))
        chosen, before, after = minimal_deadline_batch((26, 24, 22, 16), (0, 1, 2, 3), 32, 2, (0,))
        self.assertEqual((chosen, before, after), ((0, 3), 8, 7))

    def test_zero_gain_batch_is_skipped_without_advancing_final(self):
        self.assertEqual(minimal_deadline_batch((30, 28, 26, 24), (1, 2, 3), 32, 2), ((), 4, 4))
        with self.assertRaises(ValueError):
            minimal_deadline_batch((30,), (0,), 32, 2)
        with self.assertRaises(ValueError):
            minimal_deadline_batch((26,), (), 32, 2, (0,))

    def test_multiple_ancestors_can_be_required_together(self):
        self.assertEqual(minimal_deadline_batch((26, 24, 22), (0, 1, 2), 32, 2), ((0, 1, 2), 5, 4))
        self.assertEqual(minimal_deadline_batch((18, 15, 12), (0, 1, 2), 24, 3), ((0, 1, 2), 4, 3))

    def test_forecast_matches_scalar_decode_simulation_for_multiple_s_k(self):
        rng = random.Random(17)
        for stages, stride in ((8, 2), (24, 3), (32, 2)):
            for _ in range(100):
                starts = [rng.randrange(stages // stride) * stride for _ in range(rng.randrange(1, 8))]
                progress, observed, cycle = starts[:], [None] * len(starts), 0
                while None in observed:
                    cycle += 1
                    old = progress[:]
                    for index, stage in enumerate(old):
                        if stage == stages:
                            continue
                        if index == 0 or old[index - 1] >= stage + stride:
                            progress[index] += stride
                            if progress[index] == stages:
                                observed[index] = cycle
                self.assertEqual(tuple(observed), ordinary_chain_finish(starts, stages, stride))

    def test_selection_never_mutates_progress_state_or_publication(self):
        lanes = self.lanes()
        focus = find_critical_corridor(lanes, lanes[0], {lane.branch for lane in lanes}, 5, 2)
        cache = RavenPrivateStaircase.__new__(RavenPrivateStaircase)
        cache.critical_policy = "deadline"
        cache.critical_tail_guard = 2
        cache.async_goals = {lane.branch: 30 for lane in lanes}
        cache.executor = NS(schedule=NS(stages=32, step_size=2, second_stage=15),
                            metrics={"pipeline_cycles": 59}, _block_ledger=None)
        cache.async_counts = dict.fromkeys(("critical_slack_rows", "critical_plans",
                                            "critical_selected_rows", "critical_predicted_gain",
                                            "critical_gain_batches"), 0)
        active = [PrivateRow(lane, -lane.branch, None, lane.stage, lane.state, lane.state)
                  for lane in lanes[:6]]
        before = [(row.logical.stage, row.state, row.published) for row in active]
        selected = cache._select_critical_batch(active, focus, 55)
        self.assertEqual([row.logical.index for row in selected], [55, 58, 59, 60])
        self.assertEqual(before, [(row.logical.stage, row.state, row.published) for row in active])
        self.assertEqual(cache.async_counts["critical_slack_rows"], 2)

    def test_horizon_can_preserve_an_ancestor_before_root_catches_up(self):
        # Head cannot recover a missed boost on the next cycle: it will already
        # be at S-K, where private final is deliberately forbidden.
        starts, goals = (28, 26, 24, 18), (30, 28, 26, 24)
        ordinary_choice = minimal_deadline_batch(starts, (0, 1, 2, 3), 32, 2)[0]
        chosen, before, after = minimal_horizon_batch(starts, goals, (0, 1, 2, 3), 32, 2, 6)
        self.assertEqual(ordinary_choice, (3,))
        self.assertIn(0, chosen)
        self.assertLess(after, accelerated_root_finish(starts, goals, 32, 2, 6, ordinary_choice))
        self.assertLess(after, before)

    def test_horizon_general_schedules_no_mutation_and_exact_all_batch_deadline(self):
        for stages, stride in ((8, 2), (24, 3), (32, 2)):
            starts = tuple(max(stride, stages - stride * offset) for offset in (3, 4, 5))
            goals = tuple(stages - stride * offset for offset in (1, 2, 3))
            eligible = tuple(index for index, start in enumerate(starts) if start + stride <= goals[index]
                             and (index == 0 or starts[index - 1] >= start + stride))
            chosen, before, after = minimal_horizon_batch(starts, goals, eligible, stages, stride, 6)
            self.assertEqual(after, accelerated_root_finish(starts, goals, stages, stride, 6, eligible))
            self.assertLessEqual(after, before)
            self.assertEqual(starts, tuple(max(stride, stages - stride * offset) for offset in (3, 4, 5)))

    def test_wavefront_preserves_bonus_and_young_boundary_not_only_current_root(self):
        starts = (26, 24, 22, 16, 14, 12, 10, 8, 6, 4, 2)
        goals = (30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10)
        eligible = tuple(range(len(starts)))
        chosen, before, after = minimal_wavefront_batch(starts, goals, eligible, 32, 2, 6, 3, 5, 2,
                                                       mandatory=(8, 9, 10))
        full = wavefront_projection(starts, goals, 32, 2, 6, 3, 5, 2, eligible)
        self.assertLessEqual(after[0], full[0])
        self.assertLessEqual(after[1], full[1])
        self.assertTrue(all(stage >= desired for stage, desired in zip(after[2], full[2], strict=True)))
        self.assertTrue(any(index >= 8 for index in chosen))
        self.assertLess(len(chosen), len(eligible))

    def test_wavefront_model_never_advances_equal_stage_parent_child_in_one_batch(self):
        with self.assertRaises(ValueError):
            wavefront_projection((2, 2), (6, 4), 8, 2, 6, 0, 2, 0, (0, 1))

    def test_sparse_batch_does_not_invent_dependency_on_previous_selected_row(self):
        lanes = self.lanes()
        # Pick a head and a grandchild whose real parent is not in the batch.
        lanes[0].stage, lanes[2].stage = 24, 26
        rows = [PrivateRow(lane, -lane.branch, lane.parent_branch, lane.stage, lane.state, lane.state)
                for lane in (lanes[0], lanes[2])]
        parents = private_decode_parent_indexes(rows)
        self.assertEqual(parents, (None, None))
        self.assertEqual(list(staircase_decode_batches((24, 26), (26, 28), 2, 8, parents)),
                         [((0, 24), (1, 26))])
        with self.assertRaisesRegex(ValueError, "unresolved parent dependency"):
            list(staircase_decode_batches((24, 26), (26, 28), 2, 8))

    def test_real_selected_parent_still_blocks_child_even_when_rows_are_reordered(self):
        self.assertEqual(list(staircase_decode_batches((2, 2), (4, 4), 2, 8, (1, None))),
                         [((1, 2),), ((0, 2),)])
        with self.assertRaises(ValueError):
            list(staircase_decode_batches((2,), (4,), 2, 8, (0,)))

    def test_gap_closure_backpropagates_producer_demand_until_existing_slack(self):
        starts = (26, 24, 22, 16, 14, 12, 10, 8, 6, 2, 2)
        chosen, deferred = close_wavefront_gap(starts, (8, 9), tuple(range(10)), 32, 2)
        self.assertEqual(chosen, (3, 4, 5, 6, 7, 8, 9))
        self.assertEqual(deferred, 0)
        after = tuple(stage + (2 if index in chosen else 0) for index, stage in enumerate(starts))
        for index in chosen:
            if index:
                self.assertGreater(after[index - 1], after[index])

    def test_gap_closure_cannot_force_ineligible_q2_or_private_final(self):
        self.assertEqual(close_wavefront_gap((26, 24, 22), (2,), (1, 2), 32, 2), ((), 1))
        self.assertEqual(close_wavefront_gap((30, 28, 26), (2,), (1, 2), 32, 2), ((1, 2), 0))
        self.assertEqual(close_wavefront_gap((21, 18, 15), (2,), (1, 2), 24, 3), ((1, 2), 0))

    def test_headroom_is_k_aligned_non_cumulative_and_cannot_reach_final(self):
        for stages, stride in ((8, 2), (24, 3), (32, 2)):
            for goal in range(0, stages, stride):
                for batches in (0, 1, 2, 99):
                    effective = critical_goal_limit(goal, stages, stride, batches)
                    self.assertEqual(effective % stride, 0)
                    self.assertGreaterEqual(effective, goal)
                    self.assertLessEqual(effective, stages - stride)
                    self.assertEqual(effective, critical_goal_limit(goal, stages, stride, batches))
        for args in ((32, 32, 2, 1), (21, 24, 3, -1), (3, 32, 2, 1)):
            with self.assertRaises(ValueError):
                critical_goal_limit(*args)

    def test_headroom_only_changes_existing_critical_computational_budget(self):
        lanes = self.lanes()
        cache = RavenPrivateStaircase.__new__(RavenPrivateStaircase)
        cache.async_goals = {lane.branch: lane.stage for lane in lanes}
        cache.critical_headroom = 2
        cache.executor = NS(schedule=NS(stages=32, step_size=2))
        focus = CriticalCorridor(tuple(lanes[:4]), tuple(lanes[4:6]))
        before = cache.async_goals.copy()
        for _ in range(3):
            self.assertEqual(cache._critical_goal(lanes[3].branch, focus), 20)
        self.assertEqual(cache._critical_goal(lanes[6].branch, focus), 10)
        self.assertEqual(cache._critical_goal(lanes[3].branch, None), 16)
        self.assertEqual(cache.async_goals, before)
        self.assertEqual([lane.stage for lane in lanes], [26, 24, 22, 16, 14, 12, 10])

    def test_budget_keeps_real_chain_and_measures_root_not_last_guard(self):
        lanes = self.lanes()
        focus = CriticalCorridor(tuple(lanes[:4]), tuple(lanes[4:]))
        cache = RavenPrivateStaircase.__new__(RavenPrivateStaircase)
        cache.critical_policy, cache.critical_tail_guard = "budget", 2
        cache.critical_headroom = 2
        cache.async_goals = {lane.branch: lane.stage for lane in lanes}
        ledger = NS(rows={lanes[3].branch: {}})
        cache.executor = NS(schedule=NS(stages=32, step_size=2, second_stage=15),
                            metrics={"pipeline_cycles": 59}, _block_ledger=ledger)
        cache.async_counts = dict.fromkeys(("critical_slack_rows", "critical_plans",
                                            "critical_selected_rows", "critical_predicted_gain",
                                            "critical_gain_batches"), 0)
        active = [PrivateRow(lane, -lane.branch, None, lane.stage, lane.state, lane.state) for lane in lanes]
        before = [(lane.stage, lane.state) for lane in lanes]
        self.assertEqual(cache._select_critical_batch(active, focus, None), active)
        plan = ledger.rows[lanes[3].branch]["private_critical_plans"][0]
        self.assertEqual((plan["root_finish_before"], plan["root_finish_after"]), (8, 7))
        self.assertEqual(before, [(lane.stage, lane.state) for lane in lanes])


if __name__ == "__main__":
    unittest.main()
