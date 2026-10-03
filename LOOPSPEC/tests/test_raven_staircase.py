import unittest
import time
from contextlib import ExitStack
from unittest.mock import patch
from types import SimpleNamespace as NS

import torch

from sglang_recurrent.loopspec.branching.manager import TimelineCursor
from sglang_recurrent.loopspec.pipeline import PipelineLane, PipelineSchedule, PrefetchedQ1Node, _fill_raven_private_q1_suffix
from sglang_recurrent.loopspec.raven_staircase import (
    PrivateRow, RavenPrivateStaircase, staircase_targets, staircase_windows, staircase_decode_batches,
)


def node():
    return NS(pre_cursors={}, core_cursors={}, post_cursors={}, child_count=0)


class FakeEvent:
    def __init__(self):
        self.finished = False
        self.waits = 0

    def record(self, stream):
        self.stream = stream.cuda_stream

    def query(self):
        return self.finished

    def synchronize(self):
        self.waits += 1
        self.finished = True


class RavenStaircaseTest(unittest.TestCase):
    def test_generic_targets_and_exact_stage_coverage_without_padding(self):
        starts = (22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2)
        stops = staircase_targets(starts, 32, 2, 6)
        self.assertEqual(stops, tuple(range(30, 9, -2)))
        seen = []
        for stage, begin, end in staircase_windows(starts, stops, 3):
            self.assertLessEqual(end - begin, 3)
            seen.extend((row, stage) for row in range(begin, end))
        expected = [(row, stage) for row, (start, stop) in enumerate(zip(starts, stops))
                    for stage in range(start, stop)]
        self.assertCountEqual(seen, expected)
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(staircase_targets((12, 9, 6, 3), 24, 3, 2), (18, 15, 12, 9))

    def test_targets_do_not_regress_unboostable_young_rows(self):
        self.assertEqual(staircase_targets((4, 2, 2, 2), 8, 2, 2), (6, 4, 2, 2))
        with self.assertRaises(ValueError):
            staircase_targets((3,), 32, 2, 6)

    def test_mixed_decode_advances_each_stage_once_with_existing_parent_kv(self):
        for starts, stages, stride in [((22, 20, 18, 2, 2, 2), 32, 2),
                                      ((12, 9, 3, 3, 3), 24, 3)]:
            stops = staircase_targets(starts, stages, stride, 6)
            progress = list(starts)
            work = 0
            for batch in staircase_decode_batches(starts, stops, stride, 3):
                self.assertLessEqual(len(batch), 3)
                for row, start in batch:
                    self.assertEqual(start, progress[row])
                    if row:
                        self.assertGreaterEqual(progress[row - 1], start + stride)
                for row, start in batch:
                    progress[row] += stride
                    work += stride
            self.assertEqual(progress, list(stops))
            self.assertEqual(work, sum(stop - start for start, stop in zip(starts, stops)))
        with self.assertRaises(ValueError):
            list(staircase_decode_batches((0,), (3,), 2, 3))

    def test_fill_consumes_an_existing_stage_zero_q1_cache_instead_of_leaving_a_hole(self):
        head = PipelineLane(stage=4, index=1, token=7, branch=1, state=0, first_token=8, context=(7,))
        cached = PrefetchedQ1Node(8, 1, 9, 10)
        child = PipelineLane(stage=0, index=2, token=8, branch=2, parent_branch=1,
                             state=1, context=(7, 8), prefetched_q1=cached,
                             prefetched_q1_suffix=(PrefetchedQ1Node(9, 2, 10, 11),))
        executor = NS(_raven_staircase=NS(cycles=6, view=lambda lane: lane),
                      schedule=PipelineSchedule(32, 2, 8), materialize_prefetched_q1=lambda lane: None)
        following, parents = [head, child], {1: 0, 2: 1}
        with patch.dict("os.environ", {"LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_FILL_Q1": "1"}):
            self.assertEqual(_fill_raven_private_q1_suffix(executor, head, following, parents, 3, 4), 4)
        self.assertIsNone(child.prefetched_q1)
        self.assertEqual((child.stage, child.first_token), (2, 9))
        self.assertEqual([lane.token for lane in following], [7, 8, 9])

    def test_fill_preserves_last_cached_rows_normal_birth_event(self):
        head = PipelineLane(stage=2, index=1, token=7, branch=1, state=0,
                            first_token=8, context=(7,),
                            prefetched_q1_suffix=(PrefetchedQ1Node(8, 1, 9, 10),))
        following, parents = [head], {1: 0}
        executor = NS(_raven_staircase=NS(cycles=6), schedule=PipelineSchedule(32, 2, 8),
                      materialize_prefetched_q1=lambda lane: None)
        with patch.dict("os.environ", {"LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_FILL_Q1": "1"}):
            nxt = _fill_raven_private_q1_suffix(executor, head, following, parents, 2, 8)
        self.assertEqual(nxt, 4)
        self.assertEqual([(lane.token, lane.stage) for lane in following], [(7, 2), (8, 2), (9, 0)])
        self.assertIsNone(following[-1].prefetched_q1)
        self.assertEqual(parents[3], 2)

    def make_cache(self):
        cache = RavenPrivateStaircase.__new__(RavenPrivateStaircase)
        cache.promotions = cache.rejections = 0
        lane = PipelineLane(stage=4, index=1, token=7, branch=1, parent_branch=0,
                            state=1, context=(9, 7))
        private, parent, logical = node(), node(), node()
        roles = [("pre", 0), ("core", 0), ("core", 1), ("post", 1), ("core", 2), ("core", 3)]
        original = {}
        borrowed = {}
        mapping = torch.zeros((32, 10), dtype=torch.int32)
        for i, (role, stage) in enumerate(roles):
            getattr(parent, role + "_cursors")[stage] = TimelineCursor(i, 4)
            getattr(private, role + "_cursors")[stage] = TimelineCursor(6 + i, 5, owned_kv_slots=[100 + i])
            mapping[6 + i, :5] = 100 + i
            if i < 4:
                cursor = TimelineCursor(12 + i, 5)
                getattr(logical, role + "_cursors")[stage] = cursor
                original[(role, stage)] = cursor
                borrowed[(role, stage)] = [100 + i]
        nodes = {0: parent, 1: logical, -1: private}
        def get_cursors(role, stages, branches, parents):
            result = []
            for stage, branch in zip(stages, branches):
                cursors = getattr(nodes[branch], role + "_cursors")
                cursors.setdefault(stage, TimelineCursor(20 + stage, 4))
                result.append(cursors[stage])
            return result
        freed = []
        def discard(branches):
            for branch in branches:
                n = nodes.pop(branch)
                freed.extend(slot for role in ("pre", "core", "post")
                             for cursor in getattr(n, role + "_cursors").values()
                             for slot in cursor.owned_kv_slots)
        cache.manager = NS(_branch_nodes=nodes, get_or_create_cursors=get_cursors,
                           discard_branches=discard)
        cache.request = NS(prefill_len=3, endpoint_stages=(1, 3),
                           runner=NS(req_to_token_pool=NS(req_to_token=mapping)))
        cache.executor = NS(_branch_parents={})
        row = PrivateRow(lane, -1, 0, 2, 0, 1, borrowed=borrowed,
                         original_cursors=original, signature=(1, 7, (9, 7)))
        cache.rows = {1: row}
        return cache, lane, private, logical, mapping, freed

    def test_publish_needs_parent_final_and_all_roles_before_any_transfer(self):
        cache, lane, private, logical, mapping, freed = self.make_cache()
        self.assertFalse(cache.publish(lane, 0, 8))
        # Stage 3 is final in this fake schedule; its post is not computed yet
        # because logical stage 4 should include it. Add it after testing refusal.
        self.assertFalse(cache.publish(lane, 0, 7))
        self.assertEqual(private.core_cursors[0].owned_kv_slots, [101])
        cache.request.endpoint_stages = (1, 7)
        private.core_cursors[3].seq_len = 4
        self.assertFalse(cache.publish(lane, 0, 7))
        self.assertEqual(logical.pre_cursors[0].owned_kv_slots, [])
        private.core_cursors[3].seq_len = 5
        self.assertTrue(cache.publish(lane, 0, 7))
        self.assertEqual(logical.core_cursors[2].owned_kv_slots, [104])
        self.assertEqual(private.core_cursors[2].owned_kv_slots, [])
        self.assertEqual(cache.promotions, 1)
        self.assertEqual(mapping[22, 4].item(), 104)

    def test_rejection_restores_borrowed_slots_and_frees_only_private_work(self):
        cache, lane, private, logical, mapping, freed = self.make_cache()
        cache.retain(())
        self.assertEqual(cache.rows, {})
        self.assertEqual(logical.pre_cursors[0].owned_kv_slots, [100])
        self.assertCountEqual(freed, [104, 105])
        self.assertEqual(cache.rejections, 1)

    def test_same_token_different_context_cannot_publish(self):
        cache, lane, private, logical, mapping, freed = self.make_cache()
        lane.context = (8, 7)
        self.assertFalse(cache.publish(lane, 0, 7))

    def test_runtime_cached_q1_uses_private_hidden_without_mutating_source(self):
        cache, lane, *_ = self.make_cache()
        lane.prefetched_q1 = PrefetchedQ1Node(token=7, state=9, prediction=8, kv_slot=10)
        physical = cache.view(lane)
        self.assertEqual(physical.branch, -1)
        self.assertEqual(physical.prefetched_q1.state, 1)
        self.assertEqual(lane.prefetched_q1.state, 9)

    def test_requarantining_published_head_retargets_surviving_private_children(self):
        cache, lane, private, logical, mapping, freed = self.make_cache()
        cache.rows[1].published = True
        cache.serial = 0
        child_lane = PipelineLane(stage=2, index=2, token=8, branch=2, parent_branch=1)
        child = PrivateRow(child_lane, -2, 1, 2, 3, 3)
        cache.rows[2] = child
        cache.manager._branch_nodes[-2] = node()
        changes = []
        cache.manager.reparent_branch = lambda a, b: changes.append((a, b))
        def create(branch, parent):
            cache.manager._branch_nodes[branch] = node()
            return cache.manager._branch_nodes[branch]
        cache.manager._get_or_create_branch = create
        cache.manager._timeline_manager = NS(fork=lambda source: TimelineCursor(30, source.seq_len))
        cache.graph = NS(recurrent_hidden_bank=torch.zeros((8, 2)), recurrent_injected_bank=torch.zeros((8, 2)))
        cache.executor._state_slots = NS(acquire=lambda: 5)
        new = cache._new_row(lane)
        self.assertEqual(child.parent, new.alias)
        self.assertEqual(changes, [(-2, new.alias)])
        self.assertEqual(cache.executor._branch_parents[-2], new.alias)

    def test_q1_suffix_fill_is_private_not_final_and_never_duplicates_a_child(self):
        parent = PipelineLane(stage=2, index=2, token=7, branch=2, parent_branch=1,
                              state=0, first_token=8, context=(7,))
        parent.prefetched_q1_suffix = (
            PrefetchedQ1Node(8, 1, 9, 10), PrefetchedQ1Node(9, 2, 10, 11),
        )
        installed = []
        executor = NS(_raven_staircase=NS(cycles=6), schedule=PipelineSchedule(24, 3, 4),
                      materialize_prefetched_q1=lambda lane: installed.append((lane.token, lane.parent_branch)))
        following, parents = [parent], {2: 1}
        with patch.dict("os.environ", {"LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_FILL_Q1": "1"}):
            next_branch = _fill_raven_private_q1_suffix(executor, parent, following, parents, 3, 5)
            self.assertEqual(next_branch, 5)
            self.assertEqual([lane.stage for lane in following[1:]], [3, 3])
            self.assertEqual([lane.first_token for lane in following[1:]], [9, 10])
            self.assertTrue(all(lane.raven_block_tail_prediction is None for lane in following))
            self.assertEqual(installed, [(8, 2), (9, 3)])
            self.assertEqual(_fill_raven_private_q1_suffix(executor, parent, following, parents, 5, 5), 5)

    def task_cache(self):
        cache, lane, private, logical, mapping, freed = self.make_cache()
        cache.graph = NS(recurrent_hidden_bank=torch.ones((8, 2)),
                         recurrent_injected_bank=torch.full((8, 2), 2.0))
        cache.executor.schedule = PipelineSchedule(8, 2, 3)
        cache.executor.raven_block_target_core_rows = 0
        cache.executor.raven_block_target_core_launches = 0
        cache.executor.raven_block_target_post_rows = 0
        cache.active_task = None
        cache.task_serial = 0
        cache.task_counts = dict.fromkeys(("prepared", "enqueued", "completed", "discarded", "stale"), 0)
        cache.phase_seconds, cache.last_phases = {}, {}
        cache.builds = cache.core_rows = cache.launches = cache.advance_stages = cache.max_rows = 0
        cache.snapshot_copies = cache.writeback_copies = cache.readback_batches = cache.q1_births = 0
        cache.build_seconds = 0.0
        cache.no_copy, cache.compact_readback = True, False
        cache._enqueue_decode = lambda *args: (None, None, [(0, 1, torch.tensor([8]))], 2, 2, 1)
        stream = NS(cuda_stream=42, wait_event=lambda event: None)
        return cache, lane, private, logical, freed, stream

    def gpu_mocks(self, stream):
        stack = ExitStack()
        stack.enter_context(patch("torch.cuda.current_stream", return_value=stream))
        stack.enter_context(patch("torch.cuda.Event", FakeEvent))
        return stack

    def test_lifecycle_does_not_advance_or_publish_before_event_completion(self):
        cache, lane, _, _, _, stream = self.task_cache()
        with self.gpu_mocks(stream):
            task = cache._prepare_task([cache.rows[1]], (4,), (6,), time.perf_counter())
            cache.enqueue(task)
            self.assertEqual(lane.stage, 4)
            self.assertIsNone(cache.complete(task))
            self.assertEqual(lane.stage, 4)
            self.assertEqual(task.done.waits, 0)
            with self.assertRaisesRegex(RuntimeError, "shared DECODE"):
                cache.view(lane)
            with self.assertRaisesRegex(RuntimeError, "shared DECODE"):
                cache.publish(lane, 0, 7)
            with self.assertRaisesRegex(RuntimeError, "only be enqueued once"):
                cache.enqueue(task)
            with self.assertRaisesRegex(RuntimeError, "shared DECODE"):
                cache._prepare_task([cache.rows[1]], (4,), (6,), time.perf_counter())
            task.done.finished = True
            stream.cuda_stream = 43
            with self.assertRaisesRegex(RuntimeError, "second stream"):
                cache.complete(task)
            stream.cuda_stream = 42
            result = cache.complete(task)
            self.assertEqual(lane.stage, 6)
            self.assertEqual(lane.second_token, 8)
            self.assertFalse(cache.rows[1].published)
            self.assertIsNone(cache.rows[1].pending_task)
            self.assertIsNone(cache.active_task)
            self.assertEqual(task.done.waits, 1)
            self.assertIs(cache.complete(task), result)
            self.assertEqual(cache.snapshot_copies + cache.writeback_copies, 0)
            self.assertTrue(torch.equal(cache.graph.recurrent_hidden_bank, torch.ones((8, 2))))

    def test_stale_identity_and_cursor_cannot_install(self):
        for change in ("context", "cursor", "state"):
            with self.subTest(change=change):
                cache, lane, private, _, _, stream = self.task_cache()
                with self.gpu_mocks(stream):
                    task = cache._prepare_task([cache.rows[1]], (4,), (6,), time.perf_counter())
                    cache.enqueue(task)
                    if change == "context":
                        lane.context = (8, 7)
                    elif change == "cursor":
                        private.core_cursors[0].seq_len += 1
                    else:
                        lane.state = 2
                    task.done.finished = True
                    with self.assertRaisesRegex(RuntimeError, "stale private"):
                        cache.complete(task)
                    self.assertEqual(lane.stage, 4)
                    self.assertEqual(task.status, "failed")
                    self.assertEqual(cache.task_counts["stale"], 1)
                    cache.discard(task, (), wait=True)
                    self.assertIsNone(cache.active_task)

    def test_inputs_are_frozen_before_enqueue_and_second_stream_is_rejected(self):
        cache, lane, _, _, _, stream = self.task_cache()
        with self.gpu_mocks(stream):
            task = cache._prepare_task([cache.rows[1]], (4,), (6,), time.perf_counter())
            stream.cuda_stream = 43
            with self.assertRaisesRegex(RuntimeError, "second stream"):
                cache.enqueue(task)
            stream.cuda_stream = 42
            lane.parent_branch = 9
            with self.assertRaisesRegex(RuntimeError, "stale private"):
                cache.enqueue(task)
            self.assertEqual(lane.stage, 4)
            self.assertIsNone(task.done)
            cache.discard(task, (), wait=True)

    def test_pruning_pins_kv_and_hidden_until_event_then_reclaims_once(self):
        cache, lane, private, logical, freed, stream = self.task_cache()
        with self.gpu_mocks(stream):
            task = cache._prepare_task([cache.rows[1]], (4,), (6,), time.perf_counter())
            cache.enqueue(task)
            with self.assertRaisesRegex(RuntimeError, "live consumers"):
                cache.discard(task, (lane,))
            cache.retain(())
            self.assertEqual(task.status, "discard_pending")
            self.assertCountEqual(cache.state_slots(), [0, 1])
            self.assertCountEqual([row.branch for row in cache.holds()], [-1, 1])
            self.assertEqual(private.pre_cursors[0].owned_kv_slots, [100])
            self.assertEqual(freed, [])
            task.done.finished = True
            self.assertEqual(cache.complete(task)["reason"], "discarded")
            self.assertEqual(lane.stage, 4)
            self.assertEqual(logical.pre_cursors[0].owned_kv_slots, [100])
            self.assertCountEqual(freed, [104, 105])
            cache.retain(())
            self.assertCountEqual(freed, [104, 105])
            self.assertEqual(cache.task_counts["discarded"], 1)

    def test_compact_readback_keeps_index_order_and_one_host_batch(self):
        cache, lane, _, _, _, stream = self.task_cache()
        cache.compact_readback = True
        empty = torch.empty
        with self.gpu_mocks(stream), patch("torch.empty", side_effect=lambda *args, **kw:
                                           empty(*args, **{k: v for k, v in kw.items() if k != "pin_memory"})):
            task = cache._prepare_task([cache.rows[1]], (4,), (6,), time.perf_counter())
            cache.enqueue(task)
            self.assertEqual(task.packed_indexes, (0,))
            self.assertIsNotNone(task.packed_device)
            cache.complete(task, wait=True)
            self.assertEqual(lane.second_token, 8)
            self.assertEqual(cache.readback_batches, 1)
            self.assertIsNone(task.packed_device)

    def test_partial_enqueue_failure_keeps_resources_until_discard_event(self):
        cache, lane, _, _, freed, stream = self.task_cache()
        def fail(*args):
            raise RuntimeError("partial GPU submission")
        cache._enqueue_decode = fail
        with self.gpu_mocks(stream):
            task = cache._prepare_task([cache.rows[1]], (4,), (6,), time.perf_counter())
            with self.assertRaisesRegex(RuntimeError, "partial GPU"):
                cache.enqueue(task)
            self.assertEqual(task.status, "failed")
            self.assertIsNone(cache.discard(task, ()))
            self.assertEqual(freed, [])
            task.done.finished = True
            cache.complete(task)
            self.assertIsNone(cache.active_task)
            self.assertEqual(lane.stage, 4)

    def test_prepared_cancel_waits_for_quarantine_copies_without_launching_graph(self):
        cache, lane, _, _, freed, stream = self.task_cache()
        with self.gpu_mocks(stream):
            task = cache._prepare_task([cache.rows[1]], (4,), (6,), time.perf_counter())
            self.assertIsNone(cache.discard(task, ()))
            self.assertIsNone(task.done)
            self.assertEqual(freed, [])
            cache.complete(task, wait=True)
            self.assertEqual(task.ready.waits, 1)
            self.assertEqual(cache.task_counts["enqueued"], 0)
            self.assertEqual(lane.stage, 4)

    def test_no_copy_ablation_really_skips_snapshot_and_writeback_only(self):
        for no_copy in (False, True):
            with self.subTest(no_copy=no_copy):
                cache, lane, _, _, _, stream = self.task_cache()
                cache.no_copy = no_copy
                del cache._enqueue_decode  # Exercise the real implementation.
                cache.graph.role_batch_sizes = {"recurrent": (1,), "post": (1,)}
                cache.request.begin_decode_cycle = lambda: None
                stream.synchronize = lambda: None
                with self.gpu_mocks(stream):
                    work = cache._enqueue_decode([cache.rows[1]], (4,), (4,))
                    if no_copy:
                        self.assertIsNone(work[0])
                        self.assertIsNone(work[1])
                    else:
                        self.assertEqual(len(work[0]), 1)
                        self.assertNotEqual(work[0][0].data_ptr(), cache.graph.recurrent_hidden_bank[1].data_ptr())
                    result = cache._finish_build([cache.rows[1]], (4,), (4,), *work, time.perf_counter())
                    self.assertEqual(result["core_rows"], 0)
                    self.assertEqual(lane.stage, 4)
                    self.assertEqual(cache.snapshot_copies, 0 if no_copy else 2)
                    self.assertEqual(cache.writeback_copies, 0 if no_copy else 2)


if __name__ == "__main__":
    unittest.main()
