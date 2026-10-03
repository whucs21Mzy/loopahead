"""The diagnostic one-token verify graph must use prefix-only KV metadata."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)

from sglang_recurrent.loopspec.cuda_graph import RecurrentCudaGraphRunner


class SingletonVerifyCaptureTest(unittest.TestCase):
    def setUp(self):
        self.runner = object.__new__(RecurrentCudaGraphRunner)
        self.runner.singleton_verify_attention = True
        self.backend = SimpleNamespace(cuda_graph_custom_mask=torch.zeros(32))
        self.runner.singleton_verify_attn_backend = self.backend
        self.decode_backend = object()
        self.positions = torch.tensor([7, 11], dtype=torch.int64)
        self.full_lengths = torch.tensor([8, 12], dtype=torch.int32)
        self.batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            global_forward_mode=ForwardMode.DECODE,
            positions=self.positions,
            seq_lens=self.full_lengths,
        )

    def test_recurrent_uses_prefix_position_and_private_backend(self):
        self.runner.capture_role = "recurrent"
        with patch.object(
            DecodeCudaGraphRunner,
            "capture_prepare",
            return_value=(self.batch, self.decode_backend, None),
        ):
            batch, backend, _ = self.runner.capture_prepare(2)
        self.assertIs(backend, self.backend)
        self.assertIs(batch.seq_lens, self.positions)
        self.assertIs(batch.loopspec_attn_backend, self.backend)
        self.assertEqual(batch.forward_mode, ForwardMode.TARGET_VERIFY)
        self.assertEqual(batch.spec_info.draft_token_num, 1)
        self.assertEqual(batch.spec_info.custom_mask.numel(), 0)
        # Allocation still stages the *full* length, not the prefix view.
        self.assertEqual(self.full_lengths.tolist(), [8, 12])

    def test_attention_free_role_keeps_decode_metadata(self):
        self.runner.capture_role = "pre"
        with patch.object(
            DecodeCudaGraphRunner,
            "capture_prepare",
            return_value=(self.batch, self.decode_backend, None),
        ):
            batch, backend, _ = self.runner.capture_prepare(2)
        self.assertIs(backend, self.decode_backend)
        self.assertIs(batch.seq_lens, self.full_lengths)
        self.assertEqual(batch.forward_mode, ForwardMode.DECODE)

    def test_disabled_mode_does_not_change_recurrent(self):
        self.runner.capture_role = "recurrent"
        self.runner.singleton_verify_attention = False
        with patch.object(
            DecodeCudaGraphRunner,
            "capture_prepare",
            return_value=(self.batch, self.decode_backend, None),
        ):
            batch, backend, _ = self.runner.capture_prepare(2)
        self.assertIs(backend, self.decode_backend)
        self.assertIs(batch.seq_lens, self.full_lengths)
        self.assertEqual(batch.forward_mode, ForwardMode.DECODE)


if __name__ == "__main__":
    unittest.main()
