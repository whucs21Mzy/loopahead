import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS

import torch

from sglang_recurrent.loopspec.ordinary_core_k import (
    fill_core_metadata, commit_core_cursors, RavenOrdinaryCoreKGraphs,
)
from sglang_recurrent.loopspec.metadata import payload_size, payload_views, MetadataRow
from sglang_recurrent.loopspec.request import RecurrentRequest


class OrdinaryCoreKTest(unittest.TestCase):
    def test_causal_carry_is_explicit_without_changing_other_graph_defaults(self):
        class FakeAttention:
            pass
        graph = NS(model_runner=NS(model=NS(spec=NS(family="raven")),
                   tp_group=NS(world_size=1), server_args=NS(enable_lora=False,
                   enable_torch_compile=False, recurrent_step_size=3)),
                   attn_backend=FakeAttention(), singleton_verify_attention=False,
                   q1_layer_trace_enabled=False, role_batch_sizes={"recurrent": []})
        module = "sglang_recurrent.loopspec.ordinary_core_k"
        with patch.dict("os.environ", {"LOOPSPEC_RAVEN_ORDINARY_K_CARRY": "1"}), \
             patch(module + ".TritonAttnBackend", FakeAttention), \
             patch(module + ".FullCudaGraphBackend", return_value=NS()):
            self.assertTrue(RavenOrdinaryCoreKGraphs(graph, causal=False).carry)
            self.assertFalse(RavenOrdinaryCoreKGraphs(graph, causal=True).carry)
            self.assertTrue(RavenOrdinaryCoreKGraphs(graph, causal=True, carry=True).carry)

    def test_metadata_preserves_fork_position_and_state_and_does_not_advance(self):
        payload = torch.zeros(payload_size(2), dtype=torch.uint8)
        cursors = [NS(req_pool_idx=3, seq_len=9, pending_parent_req_pool_idx=None),
                   NS(req_pool_idx=4, seq_len=10, pending_parent_req_pool_idx=2)]
        fill_core_metadata(payload, cursors, [0, 77], [8, 7])
        rows, lengths = payload_views(payload, 2)
        self.assertEqual(rows[MetadataRow.PARENT_REQUEST].tolist(), [3, 2])
        self.assertEqual(rows[MetadataRow.MAPPING_COPY_LENGTH].tolist(), [0, 10])
        self.assertEqual(rows[MetadataRow.POSITION].tolist(), [9, 10])
        self.assertEqual(rows[MetadataRow.TOKEN].tolist(), [0, 77])
        self.assertEqual(rows[MetadataRow.STATE_INPUT].tolist(), [8, 7])
        self.assertEqual(lengths.tolist(), [10, 11])
        self.assertEqual([c.seq_len for c in cursors], [9, 10])

    def test_every_k_role_commits_its_own_slot_in_graph_order(self):
        for stride in (2, 3, 6):
            cursors = [[NS(seq_len=5, owned_kv_slots=[], pending_parent_req_pool_idx=12)
                        for _ in range(3)] for _ in range(stride)]
            reserved = list(range(100, 100 + stride * 3))
            commit_core_cursors(cursors, reserved)
            self.assertEqual([c.owned_kv_slots[0] for group in cursors for c in group], reserved)
            self.assertTrue(all(c.seq_len == 6 and c.pending_parent_req_pool_idx is None
                                for group in cursors for c in group))

    def test_causal_metadata_retains_virtual_parent_and_absolute_prefix(self):
        payload=torch.zeros(payload_size(3),dtype=torch.uint8)
        cursors=[NS(req_pool_idx=10+i,seq_len=20+i,
                    pending_parent_req_pool_idx=None if i==0 else -i) for i in range(3)]
        fill_core_metadata(payload,cursors,[7,8,9],[1,2,3])
        values,_=payload_views(payload,3)
        self.assertEqual(values[MetadataRow.PARENT_REQUEST].tolist(),[10,-1,-2])
        self.assertEqual(values[MetadataRow.MAPPING_COPY_LENGTH].tolist(),[0,21,22])

    def test_bad_metadata_or_reservation_is_rejected(self):
        with self.assertRaises(ValueError):
            fill_core_metadata(torch.zeros(payload_size(1), dtype=torch.uint8), [], [1], [2])
        with self.assertRaises(ValueError):
            commit_core_cursors([[NS()]], [])

    def test_grouped_dispatch_requires_matching_causal_mode_and_full_stride(self):
        for stride in (2, 3, 4):
            for graph_causal, request_causal in ((True, True), (True, False),
                                                (False, True), (False, False)):
                with self.subTest(stride=stride, graph=graph_causal, active=request_causal):
                    calls = []
                    grouped = NS(causal=graph_causal, stride=stride, shapes={2: None},
                                 execute=lambda *args: calls.append("grouped") or "fused")
                    request = object.__new__(RecurrentRequest)
                    request.runner = NS(decode_cuda_graph_runner=NS(raven_ordinary_core_k=grouped))
                    request._ordinary_causal_positions = {1: 7, 2: 8} if request_causal else None
                    request.ordinary_core_graph_launches = 0
                    request.ordinary_core_fused_cycles = 0
                    request.recurrent = lambda stages, *args: calls.append(stages) or "native"
                    result = request.recurrent_cycle([8, 12], [5, 6], [1, 2], [0, 1], [2, 3], stride)
                    if graph_causal == request_causal:
                        self.assertEqual((result, calls), ("fused", ["grouped"]))
                        self.assertEqual(request.ordinary_core_fused_cycles, 1)
                        with self.assertRaises(ValueError):
                            request.recurrent_cycle([8, 12], [5, 6], [1, 2], [0, 1], [2, 3], stride - 1)
                    else:
                        self.assertEqual(result, "native")
                        self.assertEqual(calls, [[8 + i, 12 + i] for i in range(stride)])
                        self.assertEqual(request.ordinary_core_fused_cycles, 0)

    def test_uncaptured_width_falls_back_without_changing_stage_order(self):
        request = object.__new__(RecurrentRequest)
        request.runner = NS(decode_cuda_graph_runner=NS(raven_ordinary_core_k=NS(
            causal=True, stride=3, shapes={1: None})))
        request._ordinary_causal_positions = {1: 4, 2: 5}
        request.ordinary_core_fused_cycles = 0
        calls = []
        request.recurrent = lambda stages, *args: calls.append(stages)
        request.recurrent_cycle([6, 9], [4, 5], [1, 2], [0, 1], [2, 3], 3)
        self.assertEqual(calls, [[6, 9], [7, 10], [8, 11]])
        self.assertEqual(request.ordinary_core_fused_cycles, 0)


if __name__ == '__main__':
    unittest.main()
