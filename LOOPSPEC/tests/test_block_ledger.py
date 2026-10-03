"""Model-free tests for opt-in block pipeline accounting."""

import json
import tempfile
import unittest
from types import SimpleNamespace

from sglang_recurrent.loopspec.block_ledger import (
    BlockPipelineLedger,
    completed_block_timeline,
)
from scripts.summarize_block_ledger import summarize


class FakeEvent:
    def __init__(self, ms):
        self.ms = ms

    def elapsed_time(self, other):
        return other.ms - self.ms


class BlockTimelineTest(unittest.TestCase):
    def test_three_stages_and_overlapping_role_windows(self):
        event = FakeEvent
        pending = SimpleNamespace(
            started=event(0), stage1_done=event(5),
            stage2_started=event(5), stage2_done=event(12),
            stage3_started=event(12), done=event(18), stage3_queued=True,
            stage1_role_started=event(2), stage1_role_done=event(6),
            stage2_role_started=event(2), stage2_role_done=event(6),
            role_started=event(9), role_done=event(14),
        )
        timeline = completed_block_timeline(pending)
        self.assertEqual(timeline["block_stage_gpu_sum_ms"], 18)
        self.assertEqual(timeline["block_active_ms"], 18)
        self.assertEqual(timeline["overlap_with_recorded_roles_ms"], 9)
        self.assertEqual(timeline["uncovered_vs_recorded_roles_ms"], 9)
        self.assertEqual(len(timeline["ordinary_role_windows_ms"]), 2)
        self.assertEqual(timeline["phases"]["q3"]["gpu_ms"], 7)

    def test_discarded_prefix_has_no_final_phase(self):
        event = FakeEvent
        pending = SimpleNamespace(
            started=event(0), stage1_done=event(3),
            stage2_started=event(3), stage2_done=event(8),
            stage3_started=None, done=event(9), stage3_queued=False,
            stage1_role_started=None, stage1_role_done=None,
            stage2_role_started=None, stage2_role_done=None,
            role_started=None, role_done=None,
        )
        timeline = completed_block_timeline(pending)
        self.assertEqual(timeline["block_active_ms"], 8)
        self.assertNotIn("q4", timeline["phases"])
        self.assertFalse(timeline["final_stage_queued"])

    def test_parallel_phases_use_union_for_uncovered_time(self):
        event = FakeEvent
        pending = SimpleNamespace(
            started=event(0), stage1_done=event(5),
            stage2_started=event(5), stage2_done=event(15),
            stage3_started=event(10), done=event(20), stage3_queued=True,
            stage1_role_started=None, stage1_role_done=None,
            stage2_role_started=None, stage2_role_done=None,
            role_started=event(12), role_done=event(18),
        )
        timeline = completed_block_timeline(pending)
        self.assertEqual(timeline["block_stage_gpu_sum_ms"], 25)
        self.assertEqual(timeline["block_active_ms"], 20)
        self.assertEqual(timeline["uncovered_vs_recorded_roles_ms"], 14)

    def test_split_parent_has_separate_early_ready_timing(self):
        event = FakeEvent
        pending = SimpleNamespace(
            started=event(0), stage1_done=event(5),
            stage2_started=event(5), stage2_done=event(13),
            stage3_started=event(13), done=event(20), stage3_queued=True,
            final_parent_started=event(7), final_parent_done=event(12),
            stage1_role_started=None, stage1_role_done=None,
            stage2_role_started=None, stage2_role_done=None,
            role_started=None, role_done=None,
        )
        timeline = completed_block_timeline(pending)
        self.assertEqual(timeline["split_parent_final_gpu_ms"], 5)
        self.assertEqual(timeline["split_parent_ready_before_block_ms"], 8)
        self.assertEqual(timeline["block_stage_gpu_sum_ms"], 20)


class BlockLedgerTest(unittest.TestCase):
    def test_one_file_per_request_and_terminal_status(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = BlockPipelineLedger(directory, (12, 13), 64)
            ledger.offer(
                branch=7, parent_branch=3, index=10,
                tokens=(1, 2, 3), tree_path_length=4,
                tree_node_count=16, cycle=9,
            )
            ledger.mark(7, status="committed", accepted_count=2)
            ledger.mark_if_open(7, status="discarded")
            path = ledger.write((4, 5, 6), {"pipeline_cycles": 12})
            with path.open(encoding="utf-8") as source:
                payload = json.load(source)
            self.assertEqual(payload["schema_version"], 1)
            self.assertEqual(payload["metrics"]["pipeline_cycles"], 12)
            self.assertEqual(payload["blocks"][0]["status"], "committed")
            self.assertEqual(payload["blocks"][0]["accepted_count"], 2)
            self.assertEqual(payload["prompt_tokens"], 2)
            self.assertEqual(payload["output_tokens"], 3)
            report = summarize((path,))
            self.assertEqual(report["requests"], 1)
            self.assertEqual(report["requests_with_offers"], 1)
            self.assertEqual(report["committed"], 1)
            self.assertEqual(report["offered"], 1)
            with self.assertRaises(ValueError):
                summarize((path,), min_output_tokens=4)
