import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang_recurrent.loopspec.pipeline import PipelineLane, PipelineSchedule, _birth_raven_q2_children
from sglang_recurrent.loopspec.raven_staircase import PrivateRow, RavenPrivateStaircase
from sglang_recurrent.loopspec.raven_private_decode import RavenPrivateDecodeGraphs, PrivateDecodeShape, fill_private_metadata
from sglang_recurrent.loopspec.metadata import payload_size, payload_views, MetadataRow


class Event:
    def __init__(self, finished=False):
        self.finished = finished
        self.cpu_waits = 0

    def query(self):
        return self.finished

    def synchronize(self):
        self.cpu_waits += 1
        self.finished = True


class PrivateDecodeTest(unittest.TestCase):
    def controller(self):
        cache = RavenPrivateStaircase.__new__(RavenPrivateStaircase)
        cache.async_k = True
        cache.async_timing = False
        cache.async_counts = dict.fromkeys(("jobs", "rows", "consumed", "kv_waits", "state_waits", "q2_deferred"), 0)
        cache.async_retired = []
        cache.async_q2 = False
        cache.async_readouts = []
        cache.async_counts.update(q2_batches=0, q2_rows=0, q2_births=0, q2_stale=0)
        cache.async_counts.update(block_window_jobs=0, block_window_rows=0, block_window_no_kv=0,
                                 block_window_extra_jobs=0, role_window_jobs=0, role_window_rows=0,
                                 role_window_skipped=0)
        cache.role_ready_events = {}
        cache.executor = NS(schedule=PipelineSchedule(32, 2, 8), metrics={"pipeline_cycles": 5},
                            raven_block_target_core_rows=0, raven_block_target_core_launches=0,
                            raven_block_target_post_rows=0)
        cache.graph = NS(recurrent_hidden_bank=torch.zeros((8, 2)), raven_private_decode=NS(max_width=8))
        cache.rows = {}
        cache.async_goals = {}
        cache.async_job = None
        cache.async_last_cycle = -1
        cache.core_rows = cache.launches = cache.advance_stages = 0
        return cache

    def lane(self, cache, branch, stage, parent=None, published=False):
        lane = PipelineLane(stage=stage, index=branch, token=branch + 1, branch=branch,
                            parent_branch=parent, state=branch, context=(branch + 1,))
        row = PrivateRow(lane, -branch, parent, stage, branch, branch, published=published)
        cache.rows[branch] = row
        return lane

    def job(self, cache, rows):
        job = dict(rows=tuple(rows), signatures=tuple(cache._async_identity(row) for row in rows),
                   done=Event(), started=None, ended=None, consumer_wait=None, spans=[],
                   work=(None, None, [], 2 * len(rows), 2, 0))
        return job

    def test_first_state_consumer_uses_gpu_event_not_host_wait(self):
        cache = self.controller()
        lane = self.lane(cache, 1, 6)
        cache.async_job = job = self.job(cache, [cache.rows[1]])
        waits = []
        with patch("torch.cuda.current_stream", return_value=NS(wait_event=waits.append)):
            cache.before_state_use((9,))
            self.assertIs(cache.async_job, job)
            cache.before_state_use((1,))
            self.assertEqual(waits, [job["done"]])
            self.assertEqual(job["done"].cpu_waits, 0)
            self.assertFalse(job["done"].finished)
            self.assertIsNone(cache.async_job)
            self.assertEqual(cache.async_retired, [job])
            cache._collect_async()
            self.assertEqual(cache.async_retired, [job])
            job["done"].finished = True
            cache._collect_async()
            self.assertEqual(cache.async_retired, [])

    def test_identity_mismatch_fails_closed_before_event_transfer(self):
        cache = self.controller()
        lane = self.lane(cache, 1, 6)
        cache.async_job = self.job(cache, [cache.rows[1]])
        lane.context = (99,)
        with self.assertRaisesRegex(RuntimeError, "identity changed"):
            cache.before_state_use((1,))
        self.assertIsNotNone(cache.async_job)

    def test_role_fences_only_wait_matching_parent_role_and_stage(self):
        cache = self.controller()
        event = Event()
        cache.role_ready_events[(-1, "core", 8)] = event
        waits = []
        with patch("torch.cuda.current_stream", return_value=NS(wait_event=waits.append)):
            cache.wait_kv("core", 7, (-1,))
            cache.wait_kv("post", 8, (-1,))
            self.assertEqual(waits, [])
            cache.wait_kv("core", 8, (-1, -1))
            self.assertEqual(waits, [event])
            self.assertEqual(event.cpu_waits, 0)

    def test_independent_batch_excludes_state_or_pending_kv_dependencies(self):
        cache = self.controller()
        self.lane(cache, 1, 8)
        cache.async_job = self.job(cache, [cache.rows[1]])
        event = Event()
        cache.role_ready_events[(-1, "core", 6)] = event
        self.assertEqual(cache.independent_rows((-1, 2, 3), (0, -1, -1), (8, 6, 0)), (2,))
        event.finished = True
        self.assertEqual(cache.independent_rows((-1, 2, 3), (0, -1, -1), (8, 6, 0)), (1, 2))

    def test_one_k_batch_no_q2_suppression_and_general_schedule(self):
        for stages, stride, second_step in ((32, 2, 8), (24, 3, 4)):
            with self.subTest(stages=stages):
                cache = self.controller()
                cache.executor.schedule = PipelineSchedule(stages, stride, second_step)
                head = self.lane(cache, 1, stages - 3 * stride)
                q2 = self.lane(cache, 2, stride * (second_step - 1), 1)
                child = self.lane(cache, 3, stride, 2)
                cache.async_goals = {1: stages - stride, 2: q2.stage + stride, 3: child.stage + stride}
                submitted = []
                def enqueue(rows, starts, stops, *, asynchronous):
                    submitted.append((starts, stops))
                    self.assertTrue(asynchronous)
                    self.assertTrue(all(stop - start == stride for start, stop in zip(starts, stops)))
                    return self.job(cache, rows)
                cache._enqueue_private_decode = enqueue
                self.assertTrue(cache.launch_async_step((head, q2, child)))
                self.assertEqual(q2.stage, stride * (second_step - 1))
                self.assertEqual(cache.async_counts["q2_deferred"], 1)
                self.assertEqual(head.stage, stages - 2 * stride)
                self.assertEqual(child.stage, 2 * stride)
                self.assertFalse(cache.launch_async_step((head, q2, child)))
                self.assertEqual(len(submitted), 1)

    def test_buffer_audit_rejects_shared_inputs_and_attention_scratch(self):
        graph = NS(input_ids=torch.zeros(3, dtype=torch.int64), out_cache_loc=torch.zeros(3, dtype=torch.int64))
        names = ("kv_indptr", "cuda_graph_kv_indices", "cuda_graph_attn_logits", "cuda_graph_attn_lse", "cuda_graph_num_kv_splits")
        graph.attn_backend = NS(**{name: torch.zeros(3) for name in names})
        private = RavenPrivateDecodeGraphs.__new__(RavenPrivateDecodeGraphs)
        private.graph = graph
        private.attn = NS(**{name: torch.zeros(3) for name in names})
        shape = PrivateDecodeShape(None, torch.zeros(12, dtype=torch.uint8), torch.zeros(3, dtype=torch.int64), None, None, None, None, None)
        private.shapes = {("recurrent", 3): shape}
        private._audit()
        shape.cache_locs = graph.out_cache_loc
        with self.assertRaisesRegex(RuntimeError, "aliases public"):
            private._audit()
        shape.cache_locs = torch.zeros(3, dtype=torch.int64)
        private.attn.kv_indptr = graph.attn_backend.kv_indptr
        with self.assertRaisesRegex(RuntimeError, "aliases normal attention"):
            private._audit()

    def test_q2_compact_readout_birth_is_not_final_authorization(self):
        cache = self.controller()
        cache.async_q2 = True
        parent = self.lane(cache, 1, 16)
        parent.first_token = 7
        job = self.job(cache, [cache.rows[1]])
        job.update(readout_indexes=(0,), readout_identities=(cache._readout_identity(cache.rows[1]),),
                   readout_host=torch.tensor([9]))
        cache.async_job = job
        cache.async_readouts.append(job)
        waits = []
        with patch("torch.cuda.current_stream", return_value=NS(wait_event=waits.append)):
            readouts = cache.take_async_q2((parent,))
        self.assertEqual(readouts, (parent,))
        self.assertEqual(parent.second_token, 9)
        self.assertFalse(cache.rows[1].published)
        self.assertEqual(job["done"].cpu_waits, 1)
        self.assertEqual(cache.take_async_q2((parent,)), ())
        executor = NS(schedule=cache.executor.schedule, _raven_staircase=cache)
        lanes, parents = [parent], {1: None}
        next_branch = _birth_raven_q2_children(executor, readouts, lanes, parents, 10, 100)
        self.assertEqual(next_branch, 11)
        self.assertEqual((lanes[-1].stage, lanes[-1].token, lanes[-1].parent_branch), (0, 9, 1))
        self.assertEqual(lanes[-1].context, parent.context + (9,))
        self.assertEqual(_birth_raven_q2_children(executor, readouts, lanes, parents, next_branch, 100), 11)

    def test_q2_identity_stale_and_equal_q1(self):
        for token, live in ((7, True), (9, False)):
            cache = self.controller()
            cache.async_q2 = True
            parent = self.lane(cache, 1, 16)
            parent.first_token = 7
            job = self.job(cache, [cache.rows[1]])
            job.update(readout_indexes=(0,), readout_identities=(cache._readout_identity(cache.rows[1]),),
                       readout_host=torch.tensor([token]))
            cache.async_readouts.append(job)
            result = cache.take_async_q2((parent,) if live else ())
            self.assertIsNone(parent.second_token)
            self.assertEqual(job["done"].cpu_waits, int(live))
            self.assertEqual(len(result), int(live))

    def test_async_q2_crossing_and_capacity_on_different_schedules(self):
        for stages, stride, second in ((32, 2, 8), (24, 3, 4)):
            cache = self.controller()
            cache.async_q2 = True
            cache.executor.schedule = PipelineSchedule(stages, stride, second)
            lane = self.lane(cache, 1, (second - 1) * stride)
            cache.async_goals = {1: lane.stage + stride}
            def enqueue(rows, starts, stops, *, asynchronous):
                job = self.job(cache, rows)
                job['work'] = (None, None, [(0, 1, torch.tensor([9]))], stride, stride, 1)
                return job
            cache._enqueue_private_decode = enqueue
            self.assertTrue(cache.launch_async_step((lane,)))
            self.assertEqual(lane.stage, second * stride)
            self.assertEqual(cache.async_counts['q2_deferred'], 0)
            self.assertEqual(len(cache.async_readouts), 1)
            self.assertFalse(cache.rows[1].published)
        cache = self.controller()
        cache.async_q2 = True
        lane = self.lane(cache, 1, 14)
        cache.async_goals = {1: 16}
        lanes = [lane] + [PipelineLane(stage=0, index=i, token=i, branch=i) for i in range(2, cache.executor.schedule.max_rows + 1)]
        self.assertFalse(cache.launch_async_step(lanes))
        self.assertEqual(lane.stage, 14)
        self.assertEqual(cache.async_counts['q2_deferred'], 1)
        cache = self.controller()
        cache.async_q2 = True
        cache.graph.role_batch_sizes = {"pre": [1]}
        lane = self.lane(cache, 1, 14)
        cache.async_goals = {1: 16}
        self.assertFalse(cache.launch_async_step((lane, PipelineLane(stage=0, index=2, token=3, branch=2))))
        self.assertEqual(lane.stage, 14)
        self.assertEqual(cache.async_counts['q2_deferred'], 1)

    def test_fused_metadata_exact_width_and_fork_prefix(self):
        for width in (1, 3, 4):
            for stride in (2, 3):
                aligned = (payload_size(width) + 7) // 8 * 8
                host = torch.zeros(stride * (aligned + width * 8), dtype=torch.uint8)
                for step in range(stride):
                    cursors = [NS(req_pool_idx=i + step * width, seq_len=10 + i,
                                  pending_parent_req_pool_idx=99 if i == 0 else None) for i in range(width)]
                    payload = host[step * aligned:step * aligned + payload_size(width)]
                    fill_private_metadata(payload, cursors, range(width), range(width))
                    rows, original = payload_views(payload, width)
                    self.assertEqual(rows[MetadataRow.POSITION].tolist(), list(range(10, 10 + width)))
                    self.assertEqual(original.tolist(), list(range(11, 11 + width)))
                    self.assertEqual(rows[MetadataRow.PARENT_REQUEST][0].item(), 99)
                    self.assertEqual(rows[MetadataRow.MAPPING_COPY_LENGTH].tolist(), [10] + [0] * (width - 1))
                self.assertEqual(host[stride * aligned:].view(torch.int64).numel(), width * stride)

    def test_block_window_only_advances_on_complete_parent_kv_and_skips_q2(self):
        cache = self.controller()
        cache.async_q2 = True
        head = self.lane(cache, 1, 22, parent=0)
        young = self.lane(cache, 2, 14, parent=1)
        cache.request = NS(prefill_len=100)
        cache.manager = NS(_branch_nodes={0: NS(core_cursors={22: NS(seq_len=101), 23: NS(seq_len=101)})})
        cache.async_goals = {1: 30, 2: 26}
        cache._enqueue_private_decode = lambda rows, starts, stops, **kwargs: self.job(cache, rows)
        self.assertTrue(cache.launch_async_step((head, young), block_window=True))
        self.assertEqual((head.stage, young.stage), (24, 14))
        self.assertFalse(cache.rows[1].published)
        cache = self.controller()
        head = self.lane(cache, 1, 22, parent=0)
        cache.request = NS(prefill_len=100)
        cache.manager = NS(_branch_nodes={0: NS(core_cursors={22: NS(seq_len=101)})})
        cache.async_goals = {1: 30}
        self.assertFalse(cache.launch_async_step((head,), block_window=True))
        self.assertEqual(head.stage, 22)
        self.assertEqual(cache.async_counts['block_window_no_kv'], 1)

    def test_window_descendant_q2_retains_logical_identity_but_head_q2_defers(self):
        cache = self.controller()
        cache.async_q2 = True
        head = self.lane(cache, 1, 22, parent=0)
        young = self.lane(cache, 2, 14, parent=1)
        cache.request = NS(prefill_len=100)
        cache.manager = NS(_branch_nodes={
            0: NS(core_cursors={s: NS(seq_len=101) for s in (22, 23)}),
            1: NS(core_cursors={s: NS(seq_len=102) for s in (14, 15)})})
        cache.async_goals = {1: 30, 2: 26}
        cache._enqueue_private_decode = lambda rows, starts, stops, **kwargs: self.job(cache, rows)
        self.assertTrue(cache.launch_async_step((head, young), block_window=True, block_window_head=1))
        self.assertEqual((head.stage, young.stage), (24, 16))
        self.assertEqual(cache._readout_identity(cache.rows[2])[:2], (2, 1))
        self.assertFalse(cache.rows[2].published)
        cache = self.controller()
        cache.async_q2 = True
        head = self.lane(cache, 1, 14, parent=0)
        cache.async_goals = {1: 24}
        self.assertFalse(cache.launch_async_step((head,), block_window=True, block_window_head=1))
        self.assertEqual(head.stage, 14)

    def test_window_selects_exact_context_most_advanced_continuation(self):
        cache = self.controller()
        cache.block_window = True
        root = NS(index=10, context=(7, 8), q1_block=NS(nodes=(NS(token=8), NS(token=9, prediction=10))))
        candidates = [NS(index=12, token=10, context=context, stage=stage, state=1, branch=branch)
                      for branch, stage, context in [(1, 20, (7, 8, 9, 10)),
                                                     (2, 24, (7, 8, 9, 10)),
                                                     (3, 30, (7, 6, 9, 10))]]
        selected = []
        def build(head, lanes):
            selected.append(head.branch)
            return dict(rows=1)
        def launch(lanes, **kwargs):
            self.assertEqual(kwargs, dict(block_window=True, block_window_head=2))
            cache.async_job = dict(rows=(NS(logical=candidates[1]),))
            return True
        cache.build, cache.launch_async_step = build, launch
        result = cache.prepare_block_window(root, candidates)
        self.assertEqual(selected, [2])
        self.assertTrue(result['window_launched'])
        self.assertEqual(result['enqueued_stops'], [24])
        self.assertIsNone(cache.prepare_block_window(root, candidates))

    def test_extra_k_requires_final_publication_and_only_one_credit_per_cycle(self):
        cache = self.controller()
        cache.window_extra_k = True
        cache.async_counts['block_window_extra_jobs'] = 0
        head = self.lane(cache, 1, 24, parent=0)
        cache.async_goals = {1: 30}
        cache.async_last_cycle = cache.async_window_cycle = 5
        cache.async_window_committed_cycle = cache.async_window_extra_cycle = -1
        cache.async_window_signature = (head.branch, head.index, head.token, head.context)
        cache.authorize_block_window_extra(head)
        self.assertFalse(cache.launch_async_step((head,)))
        cache.rows[1].published = True
        cache.async_window_signature = (1, head.index, 999, head.context)
        cache.authorize_block_window_extra(head)
        self.assertFalse(cache.launch_async_step((head,)))
        cache.async_window_signature = (1, head.index, head.token, head.context)
        cache.authorize_block_window_extra(head)
        cache._enqueue_private_decode = lambda rows, starts, stops, **kwargs: self.job(cache, rows)
        self.assertTrue(cache.launch_async_step((head,)))
        self.assertEqual(head.stage, 26)
        cache.async_job = None
        self.assertFalse(cache.launch_async_step((head,)))
        self.assertEqual(cache.async_counts['block_window_extra_jobs'], 1)

    def test_role_window_borrows_exact_prefix_and_waits_all_k_producers(self):
        for stages, stride, start in ((32, 2, 24), (24, 3, 12)):
            cache = self.controller()
            cache.executor.schedule = PipelineSchedule(stages, stride, 4)
            cache.role_window = True
            cache.async_window_cycle = cache.async_last_cycle = 5
            cache.async_window_extra_cycle = -1
            head = self.lane(cache, 1, start, parent=0)
            cache.async_window_signature = (1, head.index, head.token, head.context)
            cache.async_goals = {1: start + stride}
            cache.request = NS(prefill_len=100)
            physical = NS(core_cursors={})
            cache.manager = NS(_branch_nodes={-1: physical}, _timeline_manager=NS(
                fork=lambda source: NS(req_pool_idx=999, seq_len=source.seq_len,
                                       pending_parent_req_pool_idx=source.req_pool_idx, owned_kv_slots=[])))
            sources = [NS(req_pool_idx=20+i, seq_len=101, owned_kv_slots=[30+i]) for i in range(stride)]
            events = [Event() for _ in sources]
            pending = NS(lane_branch=0, records=[('core', start+i, -99, source, 100, (30+i,), 0)
                                               for i, source in enumerate(sources)],
                         block_role_events={('core', start+i):event for i,event in enumerate(events)})
            cache._consume_async = lambda: None
            def enqueue(rows, starts, stops, **kwargs):
                self.assertEqual(kwargs['dependencies'], tuple(events))
                for cursor, source in zip(physical.core_cursors.values(), sources):
                    self.assertEqual(cursor.pending_parent_req_pool_idx, source.req_pool_idx)
                    self.assertEqual(cursor.seq_len, 101)
                    self.assertEqual(cursor.owned_kv_slots, [])
                return self.job(cache, rows)
            cache._enqueue_private_decode = enqueue
            self.assertTrue(cache.prepare_role_window(NS(branch=0), pending, (head,)))
            self.assertEqual(head.stage, start+stride)
            self.assertFalse(cache.rows[1].published)
            self.assertTrue(all(source.owned_kv_slots for source in sources))
            self.assertTrue(all(event.cpu_waits == 0 for event in events))
            self.assertFalse(cache.prepare_role_window(NS(branch=0), pending, (head,)))
            self.assertEqual(cache.async_counts['role_window_jobs'], 1)

    def test_role_window_rejects_missing_producer_before_forking(self):
        cache = self.controller()
        cache.role_window = True
        cache.async_window_cycle = 5
        cache.async_window_extra_cycle = -1
        head = self.lane(cache, 1, 24, parent=0)
        cache.async_window_signature = (1, head.index, head.token, head.context)
        cache.async_goals = {1: 30}
        cache.request = NS(prefill_len=100)
        node = NS(core_cursors={})
        cache.manager = NS(_branch_nodes={-1:node})
        pending = NS(lane_branch=0, records=[], block_role_events={})
        self.assertFalse(cache.prepare_role_window(NS(branch=0), pending, (head,)))
        self.assertEqual(head.stage, 24)
        self.assertEqual(node.core_cursors, {})
        head.stage = 14
        self.assertFalse(cache.prepare_role_window(NS(branch=0), pending, (head,)))
        self.assertEqual(node.core_cursors, {})

    def test_block_release_fences_consumer_without_cpu_wait(self):
        cache = self.controller()
        head = self.lane(cache, 1, 26)
        cache.async_job = job = self.job(cache, [cache.rows[1]])
        pending = NS(private_window_job=job)
        waits = []
        with patch('torch.cuda.current_stream', return_value=NS(wait_event=waits.append)):
            cache.before_block_kv_release(pending)
        self.assertEqual(waits, [job['done']])
        self.assertEqual(job['done'].cpu_waits, 0)
        self.assertIsNone(cache.async_job)


if __name__ == "__main__":
    unittest.main()
