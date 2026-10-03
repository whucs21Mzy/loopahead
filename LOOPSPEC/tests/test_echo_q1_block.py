"""Model-free checks for the causal q1 chain verifier."""

import unittest
from unittest.mock import patch

from sglang_recurrent.loopspec.echo_q1_block import _accepted_prefix
from sglang_recurrent.loopspec.echo_tree import AdaptiveQ1BlockWidth
from sglang_recurrent.loopspec.q1_diagnostics import q1_block_diagnostics_enabled


class AcceptedPrefixTest(unittest.TestCase):
    def test_root_is_anchored_and_later_tokens_match_previous_logits(self):
        self.assertEqual(_accepted_prefix((9, 3, 4), (3, 4, 5)), 3)
        self.assertEqual(_accepted_prefix((9, 3, 4), (3, 7, 5)), 2)
        self.assertEqual(_accepted_prefix((9, 3, 4), (8, 4, 5)), 1)

    def test_rejects_malformed_inputs(self):
        with self.assertRaises(ValueError):
            _accepted_prefix((), ())
        with self.assertRaises(ValueError):
            _accepted_prefix((1, 2), (3,))


class Q1BlockDiagnosticsTest(unittest.TestCase):
    def test_diagnostics_are_opt_in(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(q1_block_diagnostics_enabled())
        with patch.dict("os.environ", {"LOOPSPEC_Q1_BLOCK_DIAGNOSTICS": "1"}, clear=True):
            self.assertTrue(q1_block_diagnostics_enabled())
        with patch.dict("os.environ", {"LOOPSPEC_Q1_BLOCK_PREFIX_DIAG": "1"}, clear=True):
            self.assertTrue(q1_block_diagnostics_enabled())


class AdaptiveQ1BlockWidthTest(unittest.TestCase):
    def test_full_acceptance_keeps_the_full_width(self):
        policy = AdaptiveQ1BlockWidth(min_observations=2)
        policy.observe(6, 6)
        policy.observe(6, 6)
        self.assertEqual(policy.choose(6, 5), 6)

    def test_repeated_tail_rejections_trim_one_node_and_probe(self):
        policy = AdaptiveQ1BlockWidth(min_observations=2, probe_interval=3)
        policy.observe(6, 5)  # four q1 children accepted; one correction token
        policy.observe(6, 5)
        self.assertEqual(policy.choose(6, 5), 5)
        self.assertEqual(policy.choose(6, 5), 5)
        self.assertEqual(policy.choose(6, 5), 6)
        self.assertEqual(policy.probes, 1)

    def test_width_at_minimum_cannot_be_trimmed(self):
        policy = AdaptiveQ1BlockWidth(min_observations=1)
        policy.observe(5, 1)
        self.assertEqual(policy.choose(5, 5), 5)
        self.assertEqual(policy.choose(3, 5), 3)
