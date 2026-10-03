import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

import torch

from sglang_recurrent.loopspec.pipeline import PipelineLane, PrefetchedQ1Node, VerifiedQ1Block
from sglang_recurrent.loopspec.raven_continuous_window import plan_continuous_window, continuous_goal_chain
from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor


class ContinuousWindowTest(unittest.TestCase):
    def path(self, stages=32, stride=2):
        nodes = tuple(PrefetchedQ1Node(10 + i, i, 11 + i, 100 + i,
                    role_kv_slots=(("pre", 0, 100 + i), ("core", 0, 200 + i),
                                   ("core", 1, 300 + i), ("post", 1, 400 + i))) for i in range(8))
        root = PipelineLane(stage=stages - stride, index=50, token=10, branch=50,
                            parent_branch=49, state=50, context=(99, 10), first_token=11,
                            q1_block=VerifiedQ1Block(nodes[:5], torch.zeros(5, 2), torch.ones(5, 2)),
                            raven_continuous_q1_nodes=nodes)
        lanes, context = [root], root.context
        for i in range(1, 9):
            context += (10 + i,)
            lanes.append(PipelineLane(stage=stages - stride * (i + 1), index=50 + i,
                         token=10 + i, branch=50 + i, parent_branch=49 + i,
                         state=50 + i, context=context, first_token=11 + i))
        lanes[8].q1_block = NS(nodes=(1,) * 5)
        return root, lanes

    def plan(self, root, lanes, policy="bridge", stages=32, stride=2, maximum=8):
        return plan_continuous_window(root, lanes, maximum=maximum, q1_next_stage=stride,
                                       stages=stages, policy=policy)

    def test_bridge_stops_before_next_root_and_reuses_consumed_q1_metadata(self):
        root, lanes = self.path()
        self.assertFalse(root.prefetched_q1_suffix)  # Already moved to born children.
        plan = self.plan(root, lanes)
        self.assertEqual(len(plan.nodes), 8)
        self.assertEqual(plan.base_width, 5)
        self.assertIs(plan.next_root, lanes[8])
        self.assertEqual(plan.lanes, tuple(lanes[:8]))
        self.assertEqual(len(root.q1_block.nodes), 5)  # CPU plan does not mutate.

    def test_cached_control_does_not_require_next_block(self):
        root, lanes = self.path()
        lanes[8].q1_block = None
        self.assertIsNone(self.plan(root, lanes))
        self.assertEqual(len(self.plan(root, lanes, "cached").nodes), 8)

    def test_missing_stage_zero_nonmonotonic_or_different_context_cannot_bridge(self):
        for field, value in (("stage", 0), ("stage", 30), ("state", None),
                             ("context", (99, 14)), ("parent_branch", 500),
                             ("first_token", 900), ("token", 900)):
            root, lanes = self.path()
            setattr(lanes[6], field, value)
            self.assertIsNone(self.plan(root, lanes), (field, value))

    def test_equal_token_sibling_or_short_block_is_not_next_root(self):
        for change in ({"parent_branch": 50}, {"context": (99, 18)},
                       {"token": 999}, {"q1_block": NS(nodes=(1,) * 3)}):
            root, lanes = self.path()
            for key, value in change.items():
                setattr(lanes[8], key, value)
            self.assertIsNone(self.plan(root, lanes))

    def test_no_extension_past_cached_q1_path_or_budget(self):
        root, lanes = self.path()
        self.assertIsNone(self.plan(root, lanes, maximum=7))
        plan = self.plan(root, lanes, "cached", maximum=7)
        self.assertEqual(len(plan.nodes), 7)
        self.assertEqual(len(self.plan(root, lanes, maximum=16).nodes), 8)
        root.raven_continuous_q1_nodes = root.raven_continuous_q1_nodes[:5]
        self.assertIsNone(self.plan(root, lanes))

    def test_general_stage_count_and_stride(self):
        root, lanes = self.path(48, 3)
        self.assertEqual(len(self.plan(root, lanes, stages=48, stride=3).nodes), 8)

    def controller(self, root, lanes):
        cache = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
        cache.raven_continuous_window_policy = "bridge"
        cache.raven_continuous_window_max_tokens = 8
        cache.raven_continuous_window_counts = dict.fromkeys(
            ("plans", "added_nodes", "ownership_skips", "accepted_extra", "next_root_reused",
             "early_map_slots", "head_goal_rows", "head_goal_stages",
             "chain_goal_rows", "chain_goal_stages"), 0)
        cache._pending_raven_q1_blocks = {}
        cache.schedule = NS(proposal_stage=1, stages=32)
        owner = NS(**{role + "_cursors": {} for role in ("pre", "core", "post")})
        for row, (role, stage) in enumerate((("pre", 0), ("core", 0), ("core", 1), ("post", 1))):
            getattr(owner, role + "_cursors")[stage] = NS(seq_len=61, req_pool_idx=row,
                owned_kv_slots=[slot for node in root.raven_continuous_q1_nodes
                                for r, s, slot in node.role_kv_slots if (r, s) == (role, stage)])
        graph = NS(raven_q1_role_graphs={("core", 0, 7): True},
                   recurrent_hidden_bank=torch.arange(256).reshape(128, 2).float(),
                   recurrent_injected_bank=torch.arange(256).reshape(128, 2).float() + 1000)
        cache.request = NS(prefill_len=10, branch_manager=NS(_branch_nodes={root.branch: owner}),
                           runner=NS(device="cpu", decode_cuda_graph_runner=graph,
                                     req_to_token_pool=NS(req_to_token=torch.zeros(4, 128, dtype=torch.int32))))
        cache._raven_staircase = None
        cache._block_ledger = None
        return cache, owner, graph

    def test_executor_snapshots_current_live_hidden_not_recycled_q1_state(self):
        root, lanes = self.path()
        cache, owner, graph = self.controller(root, lanes)
        before = owner.core_cursors[0].owned_kv_slots[:]
        self.assertTrue(cache.prepare_raven_continuous_window(root, lanes))
        self.assertEqual(len(root.q1_block.nodes), 8)
        self.assertTrue(torch.equal(root.q1_block.hidden[5:], graph.recurrent_hidden_bank[55:58]))
        self.assertTrue(torch.equal(root.q1_block.injected[5:], graph.recurrent_injected_bank[55:58]))
        self.assertEqual(root.raven_continuous_window_next_index, 58)
        self.assertEqual(owner.core_cursors[0].owned_kv_slots, before)
        self.assertEqual(cache.request.runner.req_to_token_pool.req_to_token[1, 60:68].tolist(),
                         list(range(200, 208)))
        self.assertFalse(cache.prepare_raven_continuous_window(root, lanes))

    def test_executor_falls_back_before_any_mutation_if_early_kv_owner_is_wrong(self):
        root, lanes = self.path()
        cache, owner, _ = self.controller(root, lanes)
        owner.core_cursors[0].owned_kv_slots.pop()
        before = root.q1_block
        self.assertFalse(cache.prepare_raven_continuous_window(root, lanes))
        self.assertIs(root.q1_block, before)
        self.assertEqual(cache.raven_continuous_window_counts["ownership_skips"], 1)

    def test_head_goal_only_rebases_the_final_authorized_next_root(self):
        for enabled, published, correct_index, has_block, expect in (
                (True, True, True, True, 30), (False, True, True, True, 26),
                (True, False, True, True, 26), (True, True, False, True, 26),
                (True, True, True, False, 26)):
            root, lanes = self.path()
            cache, _, _ = self.controller(root, lanes)
            head = lanes[8]
            root.raven_continuous_window_next_index = head.index if correct_index else head.index + 1
            head.q1_block = head.q1_block if has_block else None
            cache.raven_continuous_window_head_goal = enabled
            cache.schedule.step_size = 2
            private = NS(rows={head.branch: NS(published=published)},
                         async_goals={head.branch: 26}, build=Mock(return_value={"rows": 0}),
                         window_extra_k=False)
            cache._raven_staircase = private
            cache.prepare_raven_private_staircase(root, head, lanes[8:])
            self.assertEqual(private.async_goals[head.branch], expect)
            self.assertLess(private.async_goals[head.branch], 32)
            self.assertEqual(head.stage, 14)  # Goal is not computational progress.

    def test_chain_targets_keep_young_producers_and_support_general_s_k(self):
        for stages, stride in ((32, 2), (48, 3)):
            root, lanes = self.path(stages, stride)
            tracked = {lane.branch for lane in lanes}
            before = [(lane.stage, lane.state) for lane in lanes]
            plan = continuous_goal_chain(root, lanes, tracked, stages=stages, stride=stride, maximum=8)
            self.assertEqual([target for _, target in plan], [stages - stride * (i + 1) for i in range(8)])
            self.assertEqual(before, [(lane.stage, lane.state) for lane in lanes])
            plan = continuous_goal_chain(root, lanes, tracked - {lanes[3].branch},
                                          stages=stages, stride=stride, maximum=8)
            self.assertEqual(len(plan), 3)
            lanes[2].parent_branch = 500
            self.assertEqual(len(continuous_goal_chain(root, lanes, tracked,
                stages=stages, stride=stride, maximum=8)), 2)

    def test_authorized_chain_rebase_does_not_publish_descendants_or_change_hidden(self):
        head, lanes = self.path()
        cache, _, _ = self.controller(head, lanes)
        block = NS(raven_continuous_window_next_index=head.index)
        cache.raven_continuous_window_head_goal = True
        cache.raven_continuous_window_chain_goal = True
        cache.schedule.step_size = 2
        before = [(lane.stage, lane.state) for lane in lanes]
        rows = {lane.branch: NS(logical=lane, published=lane is head,
                               signature=(lane.index, lane.token, lane.context)) for lane in lanes[:8]}
        private = NS(rows=rows, async_goals={lane.branch: max(2, 26 - 2 * i) for i, lane in enumerate(lanes[:8])},
                     build=Mock(return_value={"rows": 0}), window_extra_k=False)
        cache._raven_staircase = private
        cache.prepare_raven_private_staircase(block, head, lanes)
        self.assertEqual(list(private.async_goals.values()), list(range(30, 14, -2)))
        self.assertEqual(before, [(lane.stage, lane.state) for lane in lanes])
        self.assertTrue(rows[head.branch].published)
        self.assertTrue(all(not row.published for row in list(rows.values())[1:]))


if __name__ == "__main__":
    unittest.main()
