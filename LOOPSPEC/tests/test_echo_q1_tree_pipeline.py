"""q1 tree cache must preserve LoopSpec's ordinary wavefront timing."""

import unittest
from unittest.mock import patch
from types import SimpleNamespace

from sglang_recurrent.loopspec.pipeline import (
    PipelineLane,
    PipelineResult,
    PipelineSchedule,
    PrefetchedQ1Node,
    PrefetchedQ2Node,
    _block_path_suspension_ids,
    _find_raven_block_continuation,
    _inherit_q1_tree_overlay,
    _raven_continuation_finishes_no_later,
    continue_pipelined,
)
from sglang_recurrent.loopspec.echo_tree import (
    EchoQ1Tree,
    EchoQ1TwoTierMemory,
    has_verified_q1_continuation,
    refill_tree_with_context_logits,
)
from sglang_recurrent.loopspec.raven_block_policy import authorize_block_consumption


class Q1TreeWavefrontTest(unittest.TestCase):
    def test_ordinary_q1_overlay_without_any_tree_launch_and_delayed_promotion(self):
        from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor

        class Automaton:
            def __init__(self):
                self.inserted = []
            def insert(self, tokens):
                self.inserted.append(tuple(tokens))
            def build(self):
                pass

        automaton = Automaton()
        memory = EchoQ1TwoTierMemory(automaton, [1, 2, 3], 3)
        ex = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
        ex.echo_q1_tree, ex.tree_memory = True, memory
        ex.echo_q1_tree_overlay_delay_cycles = 2
        ex.metrics = {"pipeline_cycles": 4}
        # No tree launch or stage_path call is needed for ordinary q1 logits.
        lane = PipelineLane(stage=4, index=1, token=3, context=(1, 2, 3),
                            q1_topk=(7, 8, 9, 10))
        ex.extend_q1_tree_overlay(lane, lane)
        ex.extend_q1_tree_overlay(lane, lane)
        self.assertEqual(len(lane.q1_tree_logit_overlay), 1)
        self.assertEqual(memory.lookup_topk(lane.context), (None, None))
        self.assertEqual(memory.promoted_topk_rows, 0)
        self.assertEqual(automaton.inserted, [(1, 2, 3)])
        child = PipelineLane(stage=0, index=2, token=7, context=(1, 2, 3, 7))
        _inherit_q1_tree_overlay(ex, lane, child)
        self.assertEqual(memory.lookup_topk(lane.context, child.q1_tree_logit_overlay,
                                           current_cycle=6), (None, None))
        self.assertEqual(memory.lookup_topk(lane.context, child.q1_tree_logit_overlay,
                                           current_cycle=7), ((7, 8, 9, 10), "overlay"))
        memory.commit(lane.context, lane.q1_topk, 7, cycle=8)
        self.assertEqual(memory.lookup_topk(lane.context), ((7, 8, 9, 10), "committed"))
        self.assertEqual(memory.promoted_topk_rows, 1)
        self.assertEqual(automaton.inserted[-1], (2, 3, 7))

    def test_cache_only_tree_can_launch_at_full_ordinary_frontier_without_extra_lanes(self):
        for stages, stride, second, bonus in (
            (4, 1, None, False), (8, 2, None, False), (32, 1, None, False),
            (32, 1, 16, False), (32, 1, 16, True), (16, 2, 4, True),
        ):
            class Executor:
                schedule = PipelineSchedule(stages, stride, second)
                echo_q1_tree = True
                echo_q1_tree_depth = 6
                q1_tree_cache_only = True
                echo_q1_block_bonus_tree_cache = bonus

                def __init__(self):
                    self.full_frontier_budgets = []
                    self.max_live = 0

                def should_stop(self, output_ids):
                    return False

                def retain_branches(self, lanes, accepted_stage=None):
                    pass

                def should_prefetch_q1_tree(self, lane):
                    return True

                def launch_prefetch_q1_tree(self, lane, max_accept):
                    pass

                def forward(self, lanes):
                    self.max_live = max(self.max_live, len(lanes))
                    results = []
                    for lane in lanes:
                        if lane.pending_q1_tree_max_accept:
                            # q2 reserves alternate rows, so measure steady
                            # primary-wavefront width, not total worst-case
                            # capacity for the q2-present schedules.
                            if len(lanes) >= stages // stride:
                                self.full_frontier_budgets.append(lane.pending_q1_tree_max_accept)
                            lane.pending_q1_tree_max_accept = 0
                        end = lane.stage + stride - 1
                        results.append(PipelineResult(lane.branch, lane.token + 1,
                            proposed=end == self.schedule.proposal_stage,
                            accepted_stage=self.schedule.proposal_stage if end == stages - 1 else None))
                    return results

            executor = Executor()
            self.assertEqual(continue_pipelined(1, 80, executor), list(range(1, 81)))
            self.assertLessEqual(executor.max_live, executor.schedule.max_rows)
            self.assertIn(8 if bonus else 6, executor.full_frontier_budgets)

    def test_raven_stage0_cache_reuse_needs_exact_context_state_and_kv_gate(self):
        cached = PrefetchedQ1Node(7, 10, 8, 100)
        lane = PipelineLane(stage=0, index=4, token=7, state=10,
                            branch=6, parent_branch=5, context=(2, 3, 7),
                            prefetched_q1=cached)
        executor = SimpleNamespace(
            raven_block_reuse_wavefront=True,
            can_reuse_raven_block_continuation=lambda lane, parent: True,
        )
        def find(context=(2, 3, 7)):
            return _find_raven_block_continuation(
                executor, (lane,), index=4, token=7, context=context,
                committed_parent_branch=5,
            )
        with patch.dict("os.environ", {"LOOPSPEC_RAVEN_REUSE_STAGE0_CACHE": "1"}):
            self.assertIs(find(), lane)
            self.assertIsNone(find((1, 3, 7)))
            lane.state = 11
            self.assertIsNone(find())
            lane.state = 10
            executor.can_reuse_raven_block_continuation = lambda lane, parent: False
            self.assertIsNone(find())
        with patch.dict("os.environ", {"LOOPSPEC_RAVEN_REUSE_STAGE0_CACHE": "0"}):
            self.assertIsNone(find())

    def test_raven_consume_fallback_cannot_bypass_net_cycle_gate(self):
        class YieldGate:
            def __init__(self):
                self.calls = 0

            def should_launch(self, _width):
                self.calls += 1
                return True

        decisions = {}
        pending = set()
        yield_gate = YieldGate()
        net_gate_calls = []

        def deny_net_gain(lane, lanes):
            net_gate_calls.append((lane, tuple(lanes)))
            return False

        lane = PipelineLane(
            stage=4, index=3, token=8, branch=6,
            q1_block=SimpleNamespace(nodes=(1, 2, 3)),
        )

        def authorize():
            return authorize_block_consumption(
                lane, (lane,), enabled=True, minimum_width=2,
                pending_branches=pending, decisions=decisions,
                yield_gate=yield_gate, net_cycle_gate=deny_net_gain,
            )

        self.assertFalse(authorize())
        self.assertEqual(yield_gate.calls, 1)
        self.assertEqual(len(net_gate_calls), 1)
        self.assertIs(decisions[6], False)

        # A prior yield decision is not proof that the net-cycle gate ran.
        decisions[6] = True
        self.assertFalse(authorize())
        self.assertEqual(yield_gate.calls, 1)
        self.assertEqual(len(net_gate_calls), 2)

        pending.add(6)
        self.assertTrue(authorize())
        self.assertEqual(len(net_gate_calls), 2)

    def test_stage_zero_raven_continuation_inherits_parent_overlay(self):
        parent = PipelineLane(
            stage=20, index=3, token=8, branch=4,
            q1_tree_logit_overlay=(("exact-history", (11, 12), 7),),
        )
        child = PipelineLane(stage=0, index=4, token=9, branch=5)

        _inherit_q1_tree_overlay(SimpleNamespace(), parent, child)

        self.assertEqual(
            child.q1_tree_logit_overlay,
            (("exact-history", (11, 12), 7),),
        )

    def test_raven_continuation_prefers_exact_highest_stage_and_keeps_bonus_logits(self):
        class Executor:
            raven_block_reuse_wavefront = True

            def can_reuse_raven_block_continuation(self, lane, parent_branch):
                return lane.state != 999

            def reparent_raven_block_continuation(self, lane, parent_branch):
                lane.parent_branch = parent_branch

        executor = Executor()
        schedule = PipelineSchedule(32, 2, branch_width=2)
        exact_20 = PipelineLane(
            stage=20, index=8, token=77, state=20, branch=3,
            parent_branch=2, context=(10, 20, 30),
        )
        exact_18 = PipelineLane(
            stage=18, index=8, token=77, state=18, branch=4,
            parent_branch=2, context=(10, 20, 30),
        )
        unsafe = PipelineLane(
            stage=24, index=8, token=77, state=999, branch=5,
            parent_branch=2, context=(10, 20, 30),
        )
        wrong_context = PipelineLane(
            stage=30, index=8, token=77, state=30, branch=6,
            parent_branch=2, context=(10, 20, 31),
        )
        selected = _find_raven_block_continuation(
            executor,
            (exact_18, unsafe, wrong_context, exact_20),
            index=8,
            token=77,
            context=(10, 20, 30),
            committed_parent_branch=2,
        )
        cached_bonus = PipelineLane(
            stage=0, index=8, token=77, state=70, branch=7,
            parent_branch=2, context=(10, 20, 30),
            prefetched_q1=PrefetchedQ1Node(77, 70, 88, 0, q1_topk=(88, 89)),
        )

        self.assertIs(selected, exact_20)
        self.assertTrue(
            _raven_continuation_finishes_no_later(schedule, selected, cached_bonus)
        )
        # The cached branch's q1 row stays available to transfer onto the
        # ordinary continuation even though its stage-zero lane is discarded.
        self.assertEqual(cached_bonus.prefetched_q1.q1_topk, (88, 89))

    def test_block_suspension_requires_ancestry_and_token_alignment(self):
        block_lane = PipelineLane(
            stage=2,
            index=4,
            token=10,
            branch=2,
            parent_branch=1,
        )
        block_lane.q1_block = type("Block", (), {
            "nodes": tuple(
                PrefetchedQ1Node(token, 0, 0, 0) for token in (10, 11, 12)
            )
        })()
        matching_child = PipelineLane(
            stage=1, index=5, token=11, branch=3, parent_branch=2
        )
        q2_alternative = PipelineLane(
            stage=0, index=5, token=99, branch=4, parent_branch=2
        )
        unrelated_same_token = PipelineLane(
            stage=1, index=5, token=11, branch=5, parent_branch=1
        )
        lanes = [block_lane, matching_child, q2_alternative, unrelated_same_token]
        parents = {0: None, 1: 0, 2: 1, 3: 2, 4: 2, 5: 1}

        suspended = _block_path_suspension_ids(lanes, block_lane, parents)

        self.assertEqual(suspended, {id(block_lane), id(matching_child)})

    def test_suspended_lane_resumes_at_unchanged_stage(self):
        class Executor:
            schedule = PipelineSchedule(4, 1, branch_width=1)

            def __init__(self):
                self.calls = []
                self.did_suspend = False

            def forward(self, lanes):
                self.calls.append([(lane.index, lane.stage, lane.state) for lane in lanes])
                if not self.did_suspend:
                    self.did_suspend = True
                    lanes[0].q1_block_suspended = True
                results = []
                for lane in lanes:
                    if lane.q1_block_suspended:
                        results.append(PipelineResult(state=1234, prediction=0))
                    else:
                        results.append(PipelineResult(
                            state=(lane.state or 0) + 1,
                            prediction=lane.token + 1,
                            proposed=lane.branch == 0 and lane.stage == 0,
                            accepted_stage=0 if lane.stage == 3 else None,
                        ))
                return results

            def should_stop(self, output_ids):
                return False

            def retain_branches(self, lanes, accepted_stage=None):
                pass

        executor = Executor()
        output = continue_pipelined(10, 3, executor)

        self.assertEqual(output, [10, 11, 12])
        self.assertEqual(executor.calls[0], executor.calls[1])
        self.assertEqual(executor.calls[0][0][1], 0)
        self.assertEqual(executor.calls[1][0][1], 0)
        self.assertEqual(executor.calls[1][0][2], None)

    def test_q1_block_path_pads_to_depth_six_graph_width(self):
        tree = EchoQ1Tree.from_chain([11, 12, 13, 14])
        positions = tree.absolute_positions(20, width=6)
        mask = tree.custom_mask(20, width=6).view(6, 26)

        self.assertEqual(positions.tolist(), [20, 21, 22, 23, 20, 20])
        self.assertEqual(tuple(mask.shape), (6, 26))
        # Real nodes remain causal; padded rows only attend their own slot.
        self.assertTrue(mask[3, 23])
        self.assertFalse(mask[3, 24])
        self.assertTrue(mask[4, 24])
        self.assertFalse(mask[4, 23])

    def test_q1_topk_is_staged_then_only_promoted_at_final_commit(self):
        class Automaton:
            def __init__(self):
                self.inserted = []
                self.builds = 0

            def insert(self, tokens):
                self.inserted.append(tuple(tokens))

            def build(self):
                self.builds += 1

        automaton = Automaton()
        memory = EchoQ1TwoTierMemory(automaton, [1, 2, 3, 4], 3)
        self.assertEqual(automaton.inserted, [(1, 2, 3), (2, 3, 4)])
        self.assertEqual(automaton.builds, 1)
        selected = memory.stage_path([4, 5], [[8, 9], [10, 11]])
        rejected = memory.stage_path([4, 7], [[12, 13], [14, 15]])
        self.assertEqual(memory.lookup_topk((1, 2, 4)), (None, None))
        self.assertEqual(memory.staged_topk_rows, 4)

        # Only the selected branch reached final. The other path must not
        # overwrite this exact context's shared row or insert a speculative n-gram.
        memory.commit((1, 2, 4), selected[0], 5)
        memory.commit((2, 4, 5), selected[1], 6)
        self.assertEqual(memory.lookup_topk((1, 2, 4)), ((8, 9), "committed"))
        self.assertEqual(memory.lookup_topk((8, 9, 4)), (None, None))
        self.assertEqual(automaton.inserted[-2:], [(3, 4, 5), (4, 5, 6)])
        self.assertNotIn((4, 7), memory.verified_contexts)
        self.assertEqual(memory.promoted_topk_rows, 2)
        self.assertEqual(rejected[0], (12, 13))

    def test_branch_overlay_takes_precedence_without_global_promotion(self):
        class Automaton:
            def insert(self, tokens):
                pass

            def build(self):
                pass

        memory = EchoQ1TwoTierMemory(Automaton(), [1, 2, 3], 3)
        memory.commit((1, 2, 3), (4, 5), 4)
        key = memory.context_key((1, 2, 3))
        overlay = ((key, (7, 8)),)

        self.assertEqual(memory.lookup_topk((1, 2, 3), overlay), ((7, 8), "overlay"))
        self.assertEqual(memory.lookup_topk((1, 2, 3)), ((4, 5), "committed"))
        self.assertEqual(memory.branch_overlay_hits, 1)
        self.assertEqual(memory.branch_overlay_conflicting_hits, 1)
        self.assertEqual(memory.context_cache_hits, 1)

    def test_branch_overlay_waits_until_its_visibility_cycle(self):
        class Automaton:
            def insert(self, tokens):
                pass

            def build(self):
                pass

        memory = EchoQ1TwoTierMemory(Automaton(), [1, 2, 3], 3)
        memory.commit((1, 2, 3), (4, 5), 4)
        key = memory.context_key((1, 2, 3))
        overlay = ((key, (7, 8), 5),)

        self.assertEqual(
            memory.lookup_topk((1, 2, 3), overlay, current_cycle=4),
            ((4, 5), "committed"),
        )
        self.assertEqual(memory.branch_overlay_delayed_skips, 1)
        self.assertEqual(memory.branch_overlay_hits, 0)
        self.assertEqual(
            memory.lookup_topk((1, 2, 3), overlay, current_cycle=5),
            ((7, 8), "overlay"),
        )
        self.assertEqual(memory.branch_overlay_conflicting_hits, 1)

    def test_precommit_overlay_hit_records_later_commit_lead(self):
        class Automaton:
            def insert(self, tokens):
                pass

            def build(self):
                pass

        memory = EchoQ1TwoTierMemory(Automaton(), [1, 2, 3], 3)
        key = memory.context_key((1, 2, 3))
        overlay = ((key, (7, 8), 5),)
        self.assertEqual(
            memory.lookup_topk((1, 2, 3), overlay, current_cycle=5),
            ((7, 8), "overlay"),
        )
        self.assertEqual(memory.branch_overlay_no_committed_row_hits, 1)

        memory.commit((1, 2, 3), (7, 8), 4, cycle=8)
        self.assertEqual(memory.branch_overlay_early_commit_hits, 1)
        self.assertEqual(memory.branch_overlay_early_commit_lead_cycles, 3)

    def test_committed_logits_only_ignores_branch_overlay(self):
        class Automaton:
            def insert(self, tokens):
                pass

            def build(self):
                pass

        memory = EchoQ1TwoTierMemory(
            Automaton(), [1, 2, 3], 3, allow_branch_overlay=False
        )
        memory.commit((1, 2, 3), (4, 5), 4)
        key = memory.context_key((1, 2, 3))
        overlay = ((key, (7, 8)),)

        self.assertEqual(
            memory.lookup_topk((1, 2, 3), overlay), ((4, 5), "committed")
        )
        self.assertEqual(memory.branch_overlay_hits, 0)
        self.assertEqual(memory.context_cache_hits, 1)

    def test_context_logits_refill_preserves_history_and_respects_unique_budget(self):
        class Automaton:
            def insert(self, tokens):
                pass

            def build(self):
                pass

        memory = EchoQ1TwoTierMemory(Automaton(), [1, 2, 3], 3)
        memory.commit((1, 2, 3), (8, 9), 4)
        history = type("Buffer", (), {
            "tree_candidates": [3, 4],
            "position_ids": [0, 1],
            "attn_mask": [[1, 0], [1, 1]],
            "candidates": [[3, 4]],
            "retrieve_indices": [[0, 1]],
        })()

        buffer, stats = refill_tree_with_context_logits(
            history,
            root_token=3,
            context=(1, 2, 3),
            memory=memory,
            branch_overlay=(),
            max_nodes=4,
            breadth=2,
        )
        tree = EchoQ1Tree.from_buffer(buffer, 3)

        self.assertEqual(tree.node_count, 4)
        self.assertEqual(tree.tokens, (3, 4, 8, 9))
        self.assertEqual(
            tree.sources, ("history", "history", "context_cache", "context_cache")
        )
        self.assertIn((3, 4), [tuple(buffer.tree_candidates[index] for index in path)
                                for path in tree.paths])
        self.assertEqual(stats.added_nodes, 2)
        self.assertEqual(stats.cache_hits, 1)

    def test_context_logits_refill_uses_branch_overlay_before_committed_row(self):
        class Automaton:
            def insert(self, tokens):
                pass

            def build(self):
                pass

        memory = EchoQ1TwoTierMemory(Automaton(), [1, 2, 3], 3)
        memory.commit((1, 2, 3), (4,), 4)
        memory.commit((2, 3, 9), (4,), 10)
        history = type("Buffer", (), {
            "tree_candidates": [3], "position_ids": [0],
            "attn_mask": [[1]], "candidates": [[3]],
            "retrieve_indices": [[0]],
        })()
        key = memory.context_key((1, 2, 3))
        buffer, stats = refill_tree_with_context_logits(
            history,
            root_token=3,
            context=(1, 2, 3),
            memory=memory,
            branch_overlay=((key, (9,)),),
            max_nodes=3,
            breadth=1,
        )

        self.assertEqual(buffer.tree_candidates, [3, 9, 4])
        self.assertEqual(
            EchoQ1Tree.from_buffer(buffer, 3).sources,
            ("history", "branch_overlay", "context_cache"),
        )
        self.assertEqual(stats.overlay_hits, 1)
        self.assertEqual(stats.cache_hits, 1)

    def test_context_logits_refill_can_expand_a_history_child_without_root_row(self):
        class Automaton:
            def insert(self, tokens):
                pass

            def build(self):
                pass

        memory = EchoQ1TwoTierMemory(Automaton(), [1, 2, 3, 4], 3)
        memory.commit((2, 3, 4), (8,), 9)
        history = type("Buffer", (), {
            "tree_candidates": [3, 4],
            "position_ids": [0, 1],
            "attn_mask": [[1, 0], [1, 1]],
            "candidates": [[3, 4]],
            "retrieve_indices": [[0, 1]],
        })()

        buffer, stats = refill_tree_with_context_logits(
            history,
            root_token=3,
            context=(1, 2, 3),
            memory=memory,
            branch_overlay=(),
            max_nodes=3,
            breadth=2,
        )
        tree = EchoQ1Tree.from_buffer(buffer, 3)

        self.assertEqual(tree.tokens, (3, 4, 8))
        self.assertEqual(tree.sources, ("history", "history", "context_cache"))
        self.assertEqual(stats.added_nodes, 1)
        self.assertEqual(stats.cache_hits, 1)

    def test_fixed_budget_spine_first_preserves_alternatives(self):
        class Memory:
            rows = {
                (1, 2, 3): (4, 5, 6, 7),
                (1, 2, 3, 4): (8, 9),
                (1, 2, 3, 4, 8): (10, 11),
                (1, 2, 3, 4, 8, 10): (12, 13),
            }

            def lookup_topk(self, context, overlay):
                row = self.rows.get(tuple(context))
                return row, "committed" if row else None

        def history_root():
            return type("Buffer", (), {
                "tree_candidates": [3], "position_ids": [0],
                "attn_mask": [[1]], "candidates": [[3]],
                "retrieve_indices": [[0]],
            })()

        baseline, _ = refill_tree_with_context_logits(
            history_root(), root_token=3, context=(1, 2, 3),
            memory=Memory(), branch_overlay=(), max_nodes=6, breadth=4,
        )
        rebalanced, stats = refill_tree_with_context_logits(
            history_root(), root_token=3, context=(1, 2, 3),
            memory=Memory(), branch_overlay=(), max_nodes=6, breadth=4,
            spine_first=True, max_depth=5, collect_shape_stats=True,
        )
        old_tree = EchoQ1Tree.from_buffer(baseline, 3)
        new_tree = EchoQ1Tree.from_buffer(rebalanced, 3)
        self.assertEqual(old_tree.node_count, new_tree.node_count)
        self.assertLess(max(old_tree.depths), max(new_tree.depths))
        self.assertIn(
            (3, 4, 8, 10, 12),
            tuple(tuple(new_tree.tokens[index] for index in path)
                  for path in new_tree.paths),
        )
        self.assertIn(5, new_tree.tokens)  # one shallow fallback is reserved
        self.assertEqual(stats.spine_added_nodes, 4)
        self.assertEqual(stats.initial_nodes, 1)
        self.assertEqual(stats.main_spine_nodes, 5)
        self.assertEqual(stats.non_spine_nodes, 1)
        self.assertEqual(stats.branching_points, 1)

    def test_expansion_breadth_one_keeps_topk_memory_but_builds_a_chain(self):
        class Memory:
            rows = {
                (1, 2, 3): (4, 5, 6, 7),
                (1, 2, 3, 4): (8, 9, 10, 11),
                (1, 2, 3, 4, 8): (12, 13, 14, 15),
                (1, 2, 3, 4, 8, 12): (16, 17, 18, 19),
            }

            def lookup_topk(self, context, overlay):
                row = self.rows.get(tuple(context))
                return row, "committed" if row else None

        history = type("Buffer", (), {
            "tree_candidates": [3], "position_ids": [0],
            "attn_mask": [[1]], "candidates": [[3]],
            "retrieve_indices": [[0]],
        })()
        memory = Memory()
        buffer, stats = refill_tree_with_context_logits(
            history, root_token=3, context=(1, 2, 3), memory=memory,
            branch_overlay=(), max_nodes=6, breadth=1,
            spine_first=True, max_depth=5, spine_reserve_nodes=1,
            collect_shape_stats=True,
        )
        tree = EchoQ1Tree.from_buffer(buffer, 3)

        self.assertEqual(len(memory.rows[(1, 2, 3)]), 4)
        self.assertEqual(tree.node_count, 5)
        self.assertEqual(stats.main_spine_nodes, 5)
        self.assertEqual(stats.non_spine_nodes, 0)
        self.assertEqual(stats.branching_points, 0)
        self.assertEqual(stats.max_depth, 5)

    def test_larger_spine_reserve_trades_spine_nodes_for_alternatives(self):
        class Memory:
            rows = {
                (1, 2, 3): (4, 5, 6, 7),
                (1, 2, 3, 4): (8, 9),
                (1, 2, 3, 4, 8): (10, 11),
                (1, 2, 3, 4, 8, 10): (12, 13),
            }

            def lookup_topk(self, context, overlay):
                row = self.rows.get(tuple(context))
                return row, "committed" if row else None

        def history_root():
            return type("Buffer", (), {
                "tree_candidates": [3], "position_ids": [0],
                "attn_mask": [[1]], "candidates": [[3]],
                "retrieve_indices": [[0]],
            })()

        common = dict(
            root_token=3, context=(1, 2, 3), memory=Memory(),
            branch_overlay=(), max_nodes=6, breadth=4,
            spine_first=True, max_depth=5, collect_shape_stats=True,
        )
        narrow, narrow_stats = refill_tree_with_context_logits(
            history_root(), spine_reserve_nodes=1, **common
        )
        branchy, branchy_stats = refill_tree_with_context_logits(
            history_root(), spine_reserve_nodes=4, **common
        )

        self.assertEqual(EchoQ1Tree.from_buffer(narrow, 3).node_count, 6)
        self.assertEqual(EchoQ1Tree.from_buffer(branchy, 3).node_count, 6)
        self.assertGreater(narrow_stats.main_spine_nodes, branchy_stats.main_spine_nodes)
        self.assertLess(narrow_stats.non_spine_nodes, branchy_stats.non_spine_nodes)

    def test_q1_topk_path_alignment_is_checked_before_staging(self):
        class Automaton:
            def insert(self, tokens):
                pass

            def build(self):
                pass

        memory = EchoQ1TwoTierMemory(Automaton(), [1, 2], 2)
        with self.assertRaisesRegex(ValueError, "align"):
            memory.stage_path([2, 3], [[4]])
        self.assertEqual(memory.staged_topk_rows, 0)

    def test_static_memory_ablation_does_not_learn_from_final_commits(self):
        class Automaton:
            def __init__(self):
                self.inserted = []
                self.updated = []

            def insert(self, tokens):
                self.inserted.append(tuple(tokens))

            def build(self):
                pass

        automaton = Automaton()
        memory = EchoQ1TwoTierMemory(
            automaton, [1, 2, 3], 3, online_updates=False
        )
        staged = memory.stage_path([3], [[4, 5]])
        memory.commit((1, 2, 3), staged[0], 4)
        self.assertEqual(memory.committed_tokens, [1, 2, 3, 4])
        self.assertEqual(automaton.inserted, [(1, 2, 3)])
        self.assertEqual(memory.promoted_topk_rows, 0)
        self.assertEqual(memory.verified_contexts, {(1, 2)})

    def test_history_only_learns_verified_ngrams_without_topk(self):
        class Automaton:
            def __init__(self):
                self.inserted = []

            def insert(self, tokens):
                self.inserted.append(tuple(tokens))

            def build(self):
                pass

        automaton = Automaton()
        memory = EchoQ1TwoTierMemory(
            automaton, [1, 2, 3], 3, promote_topk=False
        )
        staged = memory.stage_path([3], [[7, 8]])
        memory.commit((1, 2, 3), staged[0], 4)
        self.assertEqual(automaton.inserted[-1], (2, 3, 4))
        self.assertEqual(memory.promoted_topk_rows, 0)

    def test_history_gate_skips_logit_only_tree_refill(self):
        verified_contexts = {(4, 5, 6)}
        matching = PipelineLane(stage=0, index=1, token=6, context=(4, 5, 6))
        missing = PipelineLane(stage=0, index=2, token=7, context=(5, 6, 7))
        self.assertTrue(has_verified_q1_continuation(matching.context, verified_contexts, 4))
        self.assertFalse(has_verified_q1_continuation(missing.context, verified_contexts, 4))

    def test_history_support_counts_only_verified_context_frequency(self):
        class Automaton:
            def insert(self, tokens):
                pass

            def build(self):
                pass

        memory = EchoQ1TwoTierMemory(Automaton(), [1, 2, 1, 2, 3], 3)
        self.assertEqual(memory.history_support((1, 2)), 2)
        self.assertEqual(memory.history_support((2, 1)), 1)
        self.assertEqual(memory.history_support((9, 9)), 0)
        for token, context in ((1, (2, 3)), (2, (3, 1)), (3, (1, 2))):
            memory.commit(context, (), token)
        self.assertEqual(memory.history_support((1, 2)), 3)

    def test_long_history_is_committed_without_inflating_gate_support(self):
        class Automaton:
            def __init__(self):
                self.inserted = []

            def insert(self, tokens):
                self.inserted.append(tuple(tokens))

            def build(self):
                pass

        automaton = Automaton()
        memory = EchoQ1TwoTierMemory(
            automaton, [1, 2, 3, 4, 5, 6, 7, 8], 4, history_span=6
        )
        self.assertEqual(automaton.inserted[:5], [
            (1, 2, 3, 4), (2, 3, 4, 5), (3, 4, 5, 6),
            (4, 5, 6, 7), (5, 6, 7, 8),
        ])
        self.assertEqual(automaton.inserted[5:], [
            (1, 2, 3, 4, 5, 6), (2, 3, 4, 5, 6, 7), (3, 4, 5, 6, 7, 8),
        ])
        self.assertEqual(memory.history_support((5, 6, 7)), 1)
        memory.commit((6, 7, 8), (), 9)
        self.assertEqual(automaton.inserted[-2:], [
            (6, 7, 8, 9), (4, 5, 6, 7, 8, 9),
        ])
        self.assertEqual(memory.history_support((6, 7, 8)), 1)

        frozen = EchoQ1TwoTierMemory(
            Automaton(), [1, 2, 3, 4, 5, 6], 4,
            history_span=6, online_updates=False,
        )
        frozen.commit((4, 5, 6), (), 7)
        self.assertEqual(frozen.history_support((4, 5, 6)), 0)

    def test_multi_token_q1_enters_one_birth_per_cycle(self):
        class Executor:
            echo_q1_tree = True
            echo_q1_tree_depth = 2
            schedule = PipelineSchedule(4, 1, branch_width=2)

            def __init__(self):
                self.batches = []
                self.retained = []
                self.tree_calls = 0
                self.materialized = []
                self.q2_materialized = []
                self.q2_reused = []
                self.committed = []
                self.events = []
                self.early_candidates = []

            def forward(self, lanes):
                self.batches.append(
                    [(lane.index, lane.stage, lane.prefetched_q1 is not None,
                      bool(lane.pending_q1_tree_max_accept))
                     for lane in lanes]
                )
                pending = next(
                    (lane for lane in lanes if lane.pending_q1_tree_max_accept), None
                )
                if pending is not None:
                    self.launch_prefetch_q1_tree(pending, pending.pending_q1_tree_max_accept)
                    self.events.append("tree_launch")
                self.events.append("role_graphs")
                if pending is not None:
                    accepted = tuple(
                        PrefetchedQ1Node(
                            pending.token + offset, 100 + pending.token + offset,
                            pending.token + offset + 1, 1000 + pending.token + offset
                        )
                        for offset in range(min(2, pending.pending_q1_tree_max_accept))
                    )
                    pending.prefetched_q1 = accepted[0]
                    pending.prefetched_q1_suffix = accepted[1:]
                    q2_accepted = tuple(
                        PrefetchedQ2Node(
                            pending.token + offset, None,
                            pending.token + offset + 1, 2000 + pending.token + offset
                        )
                        for offset in range(len(accepted))
                    )
                    pending.prefetched_q2 = q2_accepted[0]
                    pending.prefetched_q2_suffix = q2_accepted[1:]
                    pending.pending_q1_tree_max_accept = 0
                    self.events.append("tree_finish")
                results = [
                    PipelineResult(
                        state=lane.token,
                        prediction=lane.token + 1,
                        proposed=lane.stage == 0,
                        accepted_stage=0 if lane.stage == 3 else None,
                    )
                    for lane in lanes
                ]
                for lane in lanes:
                    lane.prefetched_q1 = None
                    if lane.stage == 1 and lane.prefetched_q2 is not None:
                        self.q2_reused.append(lane.index)
                        lane.prefetched_q2 = None
                return results

            def launch_prefetch_q1_tree(self, lane, max_accept):
                self.tree_calls += 1

            def prelaunch_q1_tree_for_next_cycle(self, lanes):
                pending = [lane for lane in lanes if lane.pending_q1_tree_max_accept]
                if pending:
                    self.early_candidates.append((pending[0].index, pending[0].stage))
                    self.events.append("early_hook")

            def materialize_prefetched_q1(self, lane):
                self.materialized.append((lane.index, lane.stage))

            def materialize_prefetched_q2(self, lane):
                self.q2_materialized.append((lane.index, lane.stage))

            def record_committed_final(self, lane, token):
                self.committed.append((lane.index, token))

            def should_stop(self, output_ids):
                return False

            def retain_branches(self, lanes, accepted_stage=None):
                self.retained.append([(lane.index, lane.stage) for lane in lanes])

        executor = Executor()
        self.assertEqual(continue_pipelined(1, 8, executor), list(range(1, 9)))
        self.assertEqual(executor.retained[0], [(1, 1), (2, 0)])
        self.assertEqual(
            executor.batches[:3],
            [
                [(1, 0, False, False)],
                [(1, 1, False, False), (2, 0, False, True)],
                [(1, 2, False, False), (2, 1, False, False), (3, 0, True, False)],
            ],
        )
        self.assertIn(
            ["tree_launch", "role_graphs", "tree_finish"],
            [executor.events[index:index + 3] for index in range(len(executor.events) - 2)],
        )
        self.assertIn((3, 0), executor.materialized)
        self.assertEqual(executor.early_candidates[0], (2, 0))
        self.assertLess(executor.events.index("early_hook"), executor.events.index("tree_launch"))
        self.assertIn((3, 0), executor.q2_materialized)
        self.assertIn(3, executor.q2_reused)
        self.assertLess(executor.tree_calls, len(executor.batches))
        self.assertEqual(
            [index for index, _ in executor.committed], list(range(1, 8))
        )

    def test_block_commit_passes_each_input_context_to_memory(self):
        class Executor:
            schedule = PipelineSchedule(4, 1, second_step=2, branch_width=2)
            echo_q1_tree = True
            echo_q1_tree_depth = 2

            def __init__(self):
                self.committed_contexts = []

            def should_stop(self, output_ids):
                return False

            def retain_branches(self, lanes, accepted_stage=None):
                pass

            def should_prefetch_q1_tree(self, lane):
                return True

            def launch_prefetch_q1_tree(self, lane, max_accept):
                pass

            def forward(self, lanes):
                results = []
                for lane in lanes:
                    if lane.pending_q1_tree_max_accept:
                        lane.q1_block = SimpleNamespace(nodes=(
                            PrefetchedQ1Node(2, 0, 3, 0, (30, 31)),
                            PrefetchedQ1Node(3, 0, 4, 0, (40, 41)),
                        ))
                        lane.pending_q1_tree_max_accept = 0
                    if lane.index == 1 and lane.stage == 0:
                        results.append(PipelineResult(0, 2, proposed=True))
                    elif lane.index == 1 and lane.stage == 3:
                        results.append(PipelineResult(0, 2, accepted_stage=0))
                    elif lane.index == 2 and lane.stage == 0:
                        results.append(PipelineResult(0, 3, proposed=True))
                    elif lane.index >= 3 and lane.stage == 0:
                        results.append(PipelineResult(0, lane.token + 1, proposed=True))
                    else:
                        results.append(PipelineResult(0, lane.token))
                return results

            def consume_q1_block(self, lane):
                return lane.q1_block.nodes, 2, 4

            def record_committed_final(self, lane, token):
                self.committed_contexts.append((lane.token, lane.context, token))

        executor = Executor()
        output = continue_pipelined(1, 4, executor, initial_context=(90, 91))

        self.assertEqual(output, [1, 2, 3, 4])
        self.assertEqual(
            executor.committed_contexts,
            [
                (1, (90, 91, 1), 2),
                (2, (90, 91, 1, 2), 3),
                (3, (90, 91, 1, 2, 3), 4),
            ],
        )

    def test_full_block_promotes_only_matching_bonus_q1_lane(self):
        class Executor:
            schedule = PipelineSchedule(4, 1, second_step=2, branch_width=2)
            echo_q1_tree = True
            echo_q1_tree_depth = 2
            echo_q1_block_bonus_prefetch = True
            echo_q1_block_min_tokens = 2

            def __init__(self, final_bonus, accepted_count=2, q2_prefetch=False, wavefront=False):
                self.final_bonus = final_bonus
                self.accepted_count = accepted_count
                self.q2_prefetch = q2_prefetch
                self.echo_q1_block_bonus_wavefront = wavefront
                self.retained = []
                self.bonus_attempts = 0
                self.bonus_outcomes = []

            def should_stop(self, output_ids):
                return False

            def retain_branches(self, lanes, accepted_stage=None):
                self.retained.append(tuple(
                    (lane.index, lane.token, lane.stage) for lane in lanes
                ))

            def should_prefetch_q1_tree(self, lane):
                return lane.token == 2

            def launch_prefetch_q1_tree(self, lane, max_accept):
                pass

            def record_q1_block_bonus_attempt(self):
                self.bonus_attempts += 1

            def record_q1_block_bonus_outcome(self, **outcome):
                self.bonus_outcomes.append(outcome)

            def forward(self, lanes):
                results = []
                for lane in lanes:
                    if self.q2_prefetch and lane.q1_block_bonus_candidate:
                        lane.q1_block_bonus_q2 = PipelineResult(
                            state=77, prediction=9, proposed=True,
                            proposal_action="argmax",
                        )
                        child = lane.q1_block_bonus_child
                        if child is not None:
                            child.token = lane.token + 1
                            child.context = lane.context + (child.token,)
                            child.stage = 1
                            child.state = 78
                            child.first_token = child.token + 1
                    if lane.pending_q1_tree_max_accept:
                        lane.q1_block = SimpleNamespace(nodes=(
                            PrefetchedQ1Node(2, 0, 3, 0),
                            PrefetchedQ1Node(3, 0, 4, 0),
                        ))
                        lane.pending_q1_tree_max_accept = 0
                    results.append(PipelineResult(
                        state=77 if lane.index == 4 and lane.stage == 0 else 0,
                        prediction=lane.token + 1,
                        proposed=lane.stage == 0,
                        accepted_stage=0 if lane.stage == 3 else None,
                    ))
                return results

            def consume_q1_block(self, lane):
                return lane.q1_block.nodes, self.accepted_count, self.final_bonus

        for final_bonus, accepted_count, q2_prefetch, wavefront, promoted, output in (
            (4, 2, False, False, True, [1, 2, 3, 4, 5, 6]),
            (4, 2, True, False, True, [1, 2, 3, 4, 5, 6]),
            (4, 2, True, True, True, [1, 2, 3, 4, 5, 6]),
            (9, 2, False, False, False, [1, 2, 3, 9, 10, 11]),
            (9, 1, False, False, False, [1, 2, 9, 10, 11, 12]),
        ):
            with self.subTest(final_bonus=final_bonus, accepted_count=accepted_count, q2_prefetch=q2_prefetch, wavefront=wavefront):
                executor = Executor(final_bonus, accepted_count, q2_prefetch, wavefront)
                self.assertEqual(continue_pipelined(1, 6, executor), output)
                self.assertEqual(executor.bonus_attempts, 1)
                self.assertEqual(executor.bonus_outcomes, [{
                    "full_accept": accepted_count == 2,
                    "token_match": promoted,
                    "promoted": promoted,
                    "q2_promoted": promoted and q2_prefetch,
                    "wavefront_promoted": promoted and wavefront,
                    "deferred_for_wavefront": False,
                }])
                if promoted:
                    if wavefront:
                        self.assertIn(
                            ((4, 4, 2), (5, 5, 1), (5, 9, 0)),
                            executor.retained,
                        )
                    elif q2_prefetch:
                        self.assertIn(
                            ((4, 4, 2), (5, 5, 0), (5, 9, 0)),
                            executor.retained,
                        )
                    else:
                        self.assertIn(((4, 4, 1), (5, 5, 0)), executor.retained)
                else:
                    self.assertIn((((2 + accepted_count), 9, 0),), executor.retained)

    def test_raven_full_block_reuses_matching_staged_end_lane(self):
        class Executor:
            schedule = PipelineSchedule(4, 1, branch_width=2)
            raven_q1_block = True
            raven_block_reuse_wavefront = True
            raven_block_reuse_subtree = True
            echo_q1_tree = True
            echo_q1_tree_depth = 3
            echo_q1_block_min_tokens = 2
            echo_q1_block_bonus_prefetch = True
            echo_q1_block_bonus_wavefront = True
            echo_q1_block_bonus_tree_cache = True

            def __init__(
                self, final_token=4, reuse_ready=True, accepted_count=3,
                cached_bonus=False,
            ):
                self.final_token = final_token
                self.reuse_ready = reuse_ready
                self.accepted_count = accepted_count
                self.cached_bonus = cached_bonus
                self.raven_block_wavefront_candidate_count = 0
                self.raven_block_wavefront_reuse_count = 0
                self.raven_block_wavefront_reuse_stage_sum = 0
                self.retained = []
                self.retained_overlays = []
                self.block_authorizations = []
                self.reparented = []
                self.bonus_outcomes = []
                self.overlay_rows = []
                self.materialized = []

            def should_stop(self, output_ids):
                return False

            def retain_branches(self, lanes, accepted_stage=None):
                self.retained.append(tuple(
                    (lane.index, lane.token, lane.stage, lane.state)
                    for lane in lanes
                ))
                self.retained_overlays.append(tuple(
                    (lane.index, lane.token, lane.q1_tree_logit_overlay)
                    for lane in lanes
                ))

            def forward(self, lanes):
                results = []
                for lane in lanes:
                    if lane.branch == 0 and lane.stage == 0 and lane.q1_block is None:
                        lane.q1_tree_logit_overlay = (
                            ("root-context", (90, 91), 0),
                        )
                        lane.q1_block = SimpleNamespace(nodes=(
                            PrefetchedQ1Node(1, 0, 2, 0),
                            PrefetchedQ1Node(2, 0, 3, 0),
                            PrefetchedQ1Node(3, 0, 4, 0),
                        ))
                        if self.cached_bonus:
                            lane.q1_block_bonus_nodes = (
                                PrefetchedQ1Node(4, 40, 5, 40, q1_topk=(5, 6)),
                                PrefetchedQ1Node(5, 50, 6, 50, q1_topk=(6, 7)),
                            )
                    results.append(PipelineResult(
                        state=lane.token * 100 + lane.stage,
                        prediction=lane.token + 1,
                        proposed=lane.stage == 0,
                        accepted_stage=0 if lane.stage == 3 else None,
                    ))
                return results

            def consume_q1_block(self, lane, root_prediction=None):
                self.asserted_root_prediction = root_prediction
                return lane.q1_block.nodes, self.accepted_count, self.final_token

            def authorize_raven_q1_block_consume(self, lane, lanes):
                self.block_authorizations.append((lane.branch, lane.stage))
                return True

            def can_reuse_raven_block_continuation(self, lane, parent_branch):
                return self.reuse_ready

            def reparent_raven_block_continuation(self, lane, parent_branch):
                lane.parent_branch = parent_branch
                self.reparented.append((lane.branch, parent_branch))

            def can_prefetch_q1_block_bonus(self, lane):
                return True

            def materialize_prefetched_q1(self, lane):
                self.materialized.append(lane.index)

            def extend_q1_tree_overlay(self, lane, cached_q1):
                self.overlay_rows.append(
                    (lane.state, lane.index, cached_q1.q1_topk, lane.context)
                )
                lane.q1_tree_logit_overlay += (
                    (lane.context, cached_q1.q1_topk, 7),
                )

            def record_q1_block_bonus_outcome(self, **outcome):
                self.bonus_outcomes.append(outcome)

        executor = Executor()
        output = continue_pipelined(
            1, 8, executor, initial_context=(90, 91)
        )

        self.assertEqual(output, list(range(1, 9)))
        self.assertEqual(executor.asserted_root_prediction, 2)
        self.assertEqual(executor.raven_block_wavefront_candidate_count, 1)
        self.assertEqual(executor.raven_block_wavefront_reuse_count, 1)
        self.assertEqual(executor.raven_block_wavefront_reuse_stage_sum, 1)
        self.assertGreaterEqual(len(executor.block_authorizations), 1)
        self.assertEqual(len(executor.reparented), 1)
        # Token 4 already advanced one stage when the block commits; it must
        # survive as-is instead of being rebuilt from stage zero.
        self.assertIn((4, 4, 1, 400), executor.retained[3])

        cached_bonus = Executor(cached_bonus=True)
        output = continue_pipelined(1, 8, cached_bonus)
        self.assertEqual(output, list(range(1, 9)))
        self.assertEqual(cached_bonus.materialized, [])
        bonus_context = next(
            row[3] for row in cached_bonus.overlay_rows
            if row[0] == 40 and row[1] == 4
        )
        self.assertTrue(any(
            index == 4 and token == 4
            and (bonus_context, (5, 6), 7) in overlay
            for retained in cached_bonus.retained_overlays
            for index, token, overlay in retained
        ))
        self.assertEqual(cached_bonus.bonus_outcomes[0]["promoted"], False)
        self.assertEqual(
            cached_bonus.bonus_outcomes[0]["deferred_for_wavefront"], True
        )
        self.assertIn((4, 4, 1, 400), cached_bonus.retained[3])

        mismatch = Executor(final_token=99)
        output = continue_pipelined(1, 5, mismatch)
        self.assertEqual(output, [1, 2, 3, 99, 100])
        self.assertEqual(mismatch.raven_block_wavefront_candidate_count, 0)
        self.assertEqual(mismatch.raven_block_wavefront_reuse_count, 0)
        # A correction token with no exact staged continuation still starts
        # from stage zero; the path is deliberately conservative.
        self.assertIn((4, 99, 0, None), mismatch.retained[3])
        self.assertTrue(any(
            index == 4 and token == 99
            and ("root-context", (90, 91), 0) in overlay
            for retained in mismatch.retained_overlays
            for index, token, overlay in retained
        ))

        partial = Executor(final_token=3, accepted_count=2)
        output = continue_pipelined(1, 8, partial, initial_context=(90, 91))
        self.assertEqual(output, list(range(1, 9)))
        self.assertEqual(partial.raven_block_wavefront_candidate_count, 1)
        self.assertEqual(partial.raven_block_wavefront_reuse_count, 1)
        self.assertEqual(len(partial.reparented), 1)

    def test_raven_cached_bonus_wavefront_is_deferred_until_full_block_accept(self):
        class Executor:
            schedule = PipelineSchedule(4, 1, second_step=2, branch_width=2)
            raven_q1_block = True
            echo_q1_tree = True
            echo_q1_tree_depth = 2
            echo_q1_block_bonus_prefetch = True
            echo_q1_block_bonus_wavefront = True
            echo_q1_block_bonus_tree_cache = True
            echo_q1_block_min_tokens = 2

            def __init__(self, accepted_count=2, next_token=4, schedule=None):
                if schedule is not None:
                    self.schedule = schedule
                self.accepted_count = accepted_count
                self.next_token = next_token
                self.retained = []
                self.materialized = []
                self.batches = []
                self.bonus_outcomes = []
                self.wavefront_attempts = 0
                self.ouro_prepare_calls = 0
                self.raven_block_wavefront_candidate_count = 0
                self.raven_block_wavefront_reuse_count = 0
                self.raven_block_wavefront_reuse_stage_sum = 0

            def should_stop(self, output_ids):
                return False

            def retain_branches(self, lanes, accepted_stage=None):
                self.retained.append(tuple(
                    (lane.index, lane.token, lane.stage, lane.branch)
                    for lane in lanes
                ))

            def should_prefetch_q1_tree(self, lane):
                return lane.token == 2

            def launch_prefetch_q1_tree(self, lane, max_accept):
                self.tree_budget = max_accept

            def can_prefetch_q1_block_bonus(self, lane):
                return True

            def materialize_prefetched_q1(self, lane):
                self.materialized.append((
                    lane.index,
                    lane.parent_branch,
                    lane.prefetched_q1.token,
                ))

            def record_q1_block_bonus_attempt(self):
                pass

            def record_q1_block_bonus_wavefront_attempt(self):
                self.wavefront_attempts += 1

            def record_q1_block_bonus_outcome(self, **outcome):
                self.bonus_outcomes.append(outcome)

            def prepare_q1_block_bonus(self, *args, **kwargs):
                self.ouro_prepare_calls += 1

            def forward(self, lanes):
                self.batches.append(tuple(
                    (lane.index, lane.token, lane.stage,
                     lane.q1_block_bonus_wavefront_child)
                    for lane in lanes
                ))
                results = []
                for lane in lanes:
                    if lane.pending_q1_tree_max_accept:
                        block_nodes = (
                            PrefetchedQ1Node(2, 20, 3, 200),
                            PrefetchedQ1Node(3, 30, 4, 300),
                        )
                        bonus_nodes = (
                            PrefetchedQ1Node(4, 40, 5, 400),
                            PrefetchedQ1Node(5, 50, 6, 500),
                        )
                        lane.q1_block = SimpleNamespace(nodes=block_nodes)
                        lane.q1_block_bonus_nodes = bonus_nodes
                        lane.pending_q1_tree_max_accept = 0
                        results.append(PipelineResult(20, 3, proposed=True))
                    elif lane.prefetched_q1 is not None:
                        cached = lane.prefetched_q1
                        lane.prefetched_q1 = None
                        results.append(PipelineResult(
                            cached.state, cached.prediction, proposed=True
                        ))
                    else:
                        end_stage = lane.stage + self.schedule.step_size - 1
                        results.append(PipelineResult(
                            state=lane.token * 100 + lane.stage,
                            prediction=lane.token + 1,
                            proposed=end_stage == self.schedule.proposal_stage,
                            accepted_stage=(
                                self.schedule.proposal_stage
                                if end_stage == self.schedule.stages - 1 else None
                            ),
                        ))
                return results

            def consume_q1_block(self, lane, root_prediction=None):
                return lane.q1_block.nodes, self.accepted_count, self.next_token

            def can_reuse_raven_block_continuation(self, lane, parent_branch):
                return False

        for schedule in (
            PipelineSchedule(4, 1, second_step=2, branch_width=2),
            PipelineSchedule(8, 2, branch_width=2),
        ):
            with self.subTest(schedule=schedule):
                promoted = Executor(schedule=schedule)
                output = continue_pipelined(1, 8, promoted)
                self.assertEqual(output, list(range(1, 9)))
                self.assertEqual(promoted.ouro_prepare_calls, 0)
                self.assertEqual(promoted.wavefront_attempts, 1)
                self.assertEqual(
                    [row[0] for row in promoted.materialized], [4, 5]
                )
                self.assertEqual(promoted.bonus_outcomes, [{
                    "full_accept": True,
                    "token_match": True,
                    "promoted": True,
                    "q2_promoted": False,
                    "wavefront_promoted": True,
                    "deferred_for_wavefront": False,
                }])

        rejected = Executor(accepted_count=1, next_token=99)
        continue_pipelined(1, 6, rejected)
        self.assertEqual(rejected.materialized, [])
        self.assertEqual(rejected.bonus_outcomes, [{
            "full_accept": False,
            "token_match": False,
            "promoted": False,
            "q2_promoted": False,
            "wavefront_promoted": False,
            "deferred_for_wavefront": False,
        }])

    def test_raven_full_block_falls_back_when_parent_stage_cursor_is_missing(self):
        class Executor:
            schedule = PipelineSchedule(4, 1, branch_width=2)
            raven_q1_block = True
            raven_block_reuse_wavefront = True
            raven_block_reuse_subtree = True

            def __init__(self):
                self.raven_block_wavefront_candidate_count = 0
                self.raven_block_wavefront_reuse_count = 0
                self.raven_block_wavefront_reuse_stage_sum = 0
                self.retained = []

            def should_stop(self, output_ids):
                return False

            def retain_branches(self, lanes, accepted_stage=None):
                self.retained.append(tuple(
                    (lane.index, lane.token, lane.stage, lane.state)
                    for lane in lanes
                ))

            def forward(self, lanes):
                results = []
                for lane in lanes:
                    if lane.branch == 0 and lane.stage == 0 and lane.q1_block is None:
                        lane.q1_block = SimpleNamespace(nodes=(
                            PrefetchedQ1Node(1, 0, 2, 0),
                            PrefetchedQ1Node(2, 0, 3, 0),
                            PrefetchedQ1Node(3, 0, 4, 0),
                        ))
                    results.append(PipelineResult(
                        state=lane.token * 100 + lane.stage,
                        prediction=lane.token + 1,
                        proposed=lane.stage == 0,
                        accepted_stage=0 if lane.stage == 3 else None,
                    ))
                return results

            def consume_q1_block(self, lane, root_prediction=None):
                return lane.q1_block.nodes, 3, 4

            def can_reuse_raven_block_continuation(self, lane, parent_branch):
                return False

        executor = Executor()
        output = continue_pipelined(1, 8, executor, initial_context=(90, 91))

        self.assertEqual(output, list(range(1, 9)))
        self.assertEqual(executor.raven_block_wavefront_candidate_count, 0)
        self.assertEqual(executor.raven_block_wavefront_reuse_count, 0)
        self.assertIn((4, 4, 0, None), executor.retained[3])

    def test_early_bonus_wavefront_joins_staggered_block_cycle(self):
        class Executor:
            schedule = PipelineSchedule(4, 1, second_step=2, branch_width=2)
            echo_q1_tree = True
            echo_q1_tree_depth = 2
            echo_q1_block_bonus_prefetch = True
            echo_q1_block_bonus_q2_overlap = True
            echo_q1_block_bonus_wavefront = True
            echo_q1_block_bonus_early_wavefront = True
            echo_q1_block_min_tokens = 2

            def __init__(self):
                self.batches = []
                self.bonus_attempts = 0
                self.bonus_outcomes = []

            def should_stop(self, output_ids):
                return False

            def retain_branches(self, lanes, accepted_stage=None):
                pass

            def should_prefetch_q1_tree(self, lane):
                return lane.index == 2

            def launch_prefetch_q1_tree(self, lane, max_accept):
                pass

            def can_prefetch_q1_block_bonus(self, lane):
                return True

            def prepare_q1_block_bonus(self, block_lane, bonus_lane, cached_nodes=()):
                self.asserted_bonus_parent = block_lane.branch

            def record_q1_block_bonus_attempt(self):
                self.bonus_attempts += 1

            def record_q1_block_bonus_outcome(self, **outcome):
                self.bonus_outcomes.append(outcome)

            def forward(self, lanes):
                self.batches.append(tuple(
                    (lane.index, lane.stage, lane.token, lane.q1_block_bonus_candidate)
                    for lane in lanes
                ))
                results = []
                for lane in lanes:
                    if lane.pending_q1_tree_max_accept:
                        lane.q1_block = SimpleNamespace(nodes=(
                            PrefetchedQ1Node(lane.token, 0, lane.token + 1, 0),
                            PrefetchedQ1Node(lane.token + 1, 1, lane.token + 2, 1),
                        ))
                        lane.pending_q1_tree_max_accept = 0
                    results.append(PipelineResult(
                        state=lane.index * 10 + lane.stage + 1,
                        prediction=lane.token + 1,
                        proposed=lane.stage == 0,
                        accepted_stage=0 if lane.stage == 3 else None,
                    ))
                return results

            def consume_q1_block(self, lane):
                return lane.q1_block.nodes, len(lane.q1_block.nodes), lane.q1_block.nodes[-1].prediction

    
            def record_committed_final(self, lane, token):
                pass

        executor = Executor()
        self.assertEqual(
            continue_pipelined(1, 8, executor), list(range(1, 9))
        )
        self.assertEqual(executor.bonus_attempts, 1)
        self.assertEqual(len(executor.bonus_outcomes), 1, executor.batches)
        self.assertTrue(executor.bonus_outcomes[0]["promoted"])
        self.assertTrue(executor.bonus_outcomes[0]["q2_promoted"])
        self.assertTrue(executor.bonus_outcomes[0]["wavefront_promoted"])
        # The first batch computes the bonus q1 row. In the next batch its q2
        # and the child's q1 are ordinary wavefront rows, not a side batch.
        self.assertTrue(any(
            any(index == 4 and stage == 0 and is_bonus for index, stage, _, is_bonus in batch)
            for batch in executor.batches
        ))
        self.assertTrue(any(
            any(index == 4 and stage == 1 and is_bonus for index, stage, _, is_bonus in batch)
            and any(index == 5 and stage == 0 for index, stage, _, _ in batch)
            for batch in executor.batches
        ))


if __name__ == "__main__":
    unittest.main()
