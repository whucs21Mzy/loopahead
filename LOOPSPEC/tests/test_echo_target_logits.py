"""Check that target-logit reuse preserves the native greedy decision."""

import unittest
from types import SimpleNamespace

import torch

from sglang_recurrent.loopspec.decisions import GreedyDecisionPolicy


class GreedyTargetLogitsTest(unittest.TestCase):
    def test_topk_readback_keeps_argmax_as_first_column(self):
        staged = []
        policy = GreedyDecisionPolicy.__new__(GreedyDecisionPolicy)
        policy.target_topk_width = 4
        policy.readback = SimpleNamespace(stage=lambda tensor: staged.append(tensor) or tensor.shape)
        logits = torch.tensor([[1.0, 4.0, 2.0, 3.0, 0.0]])
        batch = policy.queue(SimpleNamespace(next_token_logits=logits), {0: "final"}, ())

        self.assertEqual(batch.staged, (1, 5))
        self.assertEqual(staged[0][0, 0].item(), logits.argmax(dim=-1).item())
        self.assertEqual(set(staged[0][0, 1:].tolist()), {0, 1, 2, 3})

    def test_ordinary_q1_only_sparse_rows_and_tied_argmax(self):
        policy = GreedyDecisionPolicy.__new__(GreedyDecisionPolicy)
        policy.target_topk_width, policy.q1_topk_width = 0, 4
        logits = torch.tensor([[4., 4., 4., 4., 4.], [0., 1., 2., 3., 4.],
                               [4., 3., 2., 1., 0.], [0., 0., 5., 0., 0.]])
        choices = policy._choices(logits, {12: "final", 2: "q1", 19: "q1", 0: "q2"})
        self.assertEqual(choices.shape, (4, 5))
        self.assertEqual(choices[:, 0].tolist(), logits.argmax(-1).tolist())
        self.assertEqual(choices[[0, 3], 1:].tolist(), [[-1] * 4, [-1] * 4])
        self.assertEqual(choices[1, 1:].tolist(), [4, 3, 2, 1])
        self.assertEqual(choices[2, 1:].tolist(), [0, 1, 2, 3])

    def test_early_q1_and_target_modes_do_not_change_authoritative_token(self):
        policy = GreedyDecisionPolicy.__new__(GreedyDecisionPolicy)
        policy.q1_topk_width = 4
        logits = torch.ones((2, 5))
        for width in (0, 4):
            policy.target_topk_width = width
            choices = policy._choices(logits, {9: "q1", 1: "final"})
            self.assertEqual(choices[:, 0].tolist(), [0, 0])
            if width:
                self.assertNotIn(-1, choices[:, 1:].flatten().tolist())


if __name__ == "__main__":
    unittest.main()
