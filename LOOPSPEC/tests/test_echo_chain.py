"""Small, model-free checks for SGLang-compatible single-chain drafting."""

import unittest
import json
import logging
from io import StringIO
from types import SimpleNamespace

import torch

from sglang_recurrent.loopspec.decisions import EchoGreedyDecisionPolicy
from sglang_recurrent.loopspec.echo_bonus import EarlyBonusAutomaton
from sglang_recurrent.loopspec.pipeline import (
    AlternateDraft,
    PipelineLane,
    PipelineResult,
    PipelineSchedule,
    continue_pipelined,
)
from sglang_recurrent.server.metrics import log_decode_metrics


class ChainAutomatonTest(unittest.TestCase):
    def test_recent_modal_history_head_and_bonus_extension(self):
        automaton = EarlyBonusAutomaton(2, 3)
        automaton.seed_verified((1, 2, 3, 1, 2, 7))
        self.assertEqual(automaton.chain((1, 2), 3), (7,))
        self.assertEqual(automaton.history_head_stats((1, 2), 7), (1, 2))
        automaton.observe((2, 7), (8, 9))
        self.assertEqual(automaton.chain((1, 2), 5), (7, 8))
        self.assertEqual(
            automaton.chain_with_sources((1, 2), 5),
            ((7, 8), ("history", "bonus")),
        )
        automaton.observe_verified((2, 7), 8)
        with self.assertRaisesRegex(RuntimeError, "diverged"):
            automaton.observe_verified((99, 99), 10)

    def test_repeated_successor_beats_longer_single_occurrence(self):
        automaton = EarlyBonusAutomaton(2, 2)
        automaton.seed_verified((1, 2, 3, 1, 2, 4, 1, 2, 3))
        self.assertEqual(automaton.history_head_stats((1, 2), 3), (2, 3))
        self.assertEqual(automaton.history_head_stats((1, 2), 4), (1, 3))
        self.assertEqual(automaton.chain((1, 2), 2)[0], 3)

    def test_unsupported_history_falls_back_to_bonus(self):
        automaton = EarlyBonusAutomaton(2, 2)
        automaton.seed_verified((1, 2, 3))
        automaton.observe((1, 2), (4, 5))
        self.assertEqual(
            automaton.chain_with_sources((1, 2), 2, min_history_support=2),
            ((4,), ("bonus",)),
        )

    def test_branch_lookup_does_not_advance_a_global_cursor(self):
        automaton = EarlyBonusAutomaton(2, 2)
        automaton.seed_verified((1, 2, 3, 1, 2))
        self.assertEqual(automaton.chain((1, 2), 2), (3, 1))
        self.assertEqual(automaton.chain((7, 8), 2), ())
        self.assertEqual(automaton.chain((1, 2), 2), (3, 1))


class ChainPipelineTest(unittest.TestCase):
    def test_multi_branch_capacity_bound(self):
        schedule = PipelineSchedule(stages=4, step_size=1, second_step=2, branch_width=2)
        self.assertEqual(schedule.row_birth_sizes, [1, 2, 5, 12])
        self.assertEqual(schedule.max_rows, 20)

    def test_final_can_select_batched_alternate_q1_child(self):
        class FakeExecutor:
            schedule = PipelineSchedule(stages=2, step_size=1, branch_width=2)

            def __init__(self):
                self.seen = []

            def should_stop(self, output_ids):
                return False

            def retain_branches(self, lanes, accepted_stage=None):
                pass

            def forward(self, lanes):
                self.seen.append(tuple((lane.index, lane.token) for lane in lanes))
                results = []
                for lane in lanes:
                    if lane.stage == 0:
                        if lane.index == 1:
                            lane.q1_alternates = (AlternateDraft(3, (5,), ("history",), "history"),)
                            prediction = 2
                        else:
                            prediction = 4 if lane.token == 3 else 9
                        results.append(PipelineResult(state=lane.token, prediction=prediction, proposed=True))
                    else:
                        prediction = 3 if lane.index == 1 else 4
                        results.append(PipelineResult(state=lane.token, prediction=prediction, accepted_stage=0))
                return results

        executor = FakeExecutor()
        self.assertEqual(continue_pipelined(1, 3, executor), [1, 3, 4])
        self.assertIn((2, 3), executor.seen[1])
        self.assertIn((2, 2), executor.seen[1])
        self.assertNotIn((2, 2), executor.seen[2])

    def test_only_q1_child_carries_unused_suffix(self):
        class FakeExecutor:
            schedule = PipelineSchedule(stages=2, step_size=1)

            def __init__(self):
                self.seen = []

            def should_stop(self, output_ids):
                return False

            def retain_branches(self, lanes, accepted_stage=None):
                pass

            def forward(self, lanes):
                self.seen.append([(lane.token, lane.chain_suffix, lane.chain_suffix_sources) for lane in lanes])
                result = []
                for lane in lanes:
                    if lane.stage == 0:
                        lane.chain_suffix = (3, 4) if lane.token == 1 else (4,)
                        lane.chain_suffix_sources = ("history", "bonus") if lane.token == 1 else ("bonus",)
                        result.append(PipelineResult(state=lane.token, prediction=lane.token + 1, proposed=True))
                    else:
                        result.append(PipelineResult(state=lane.token, prediction=lane.token + 1, accepted_stage=0))
                return result

        executor = FakeExecutor()
        self.assertEqual(continue_pipelined(1, 3, executor), [1, 2, 3])
        self.assertIn((2, (3, 4), ("history", "bonus")), executor.seen[1])


class ChainMetricsTest(unittest.TestCase):
    def test_new_counters_reach_generation_log(self):
        stream = StringIO()
        logger = logging.Logger("chain-metrics-test")
        logger.addHandler(logging.StreamHandler(stream))
        stats = {
            "pipeline_cycles": 1,
            "pre_rows": 1,
            "recurrent_rows": 1,
            "post_rows": 1,
            "verified_proposals": 1,
            "first_rejections": 0,
            "second_verifications": 0,
            "second_acceptances": 0,
            "second_rejections": 0,
            "echo_chain_offered_history": 1,
            "echo_chain_selected_override": 0,
            "echo_chain_verified_history": 1,
            "echo_chain_accepted_history": 1,
        }
        log_decode_metrics(logger, 1, 0.1, stats)
        metrics = json.loads(stream.getvalue().split("generation_metrics ", 1)[1])
        self.assertEqual(metrics["echo_chain_verified_history"], 1)
        self.assertEqual(metrics["echo_chain_selected_override"], 0)

    def test_q1_block_counter_does_not_hide_pipeline_metrics(self):
        stream = StringIO()
        logger = logging.Logger("q1-tree-metrics-test")
        logger.addHandler(logging.StreamHandler(stream))
        stats = {
            "pipeline_cycles": 3,
            "pre_rows": 1,
            "recurrent_rows": 3,
            "post_rows": 2,
            "verified_proposals": 2,
            "first_rejections": 0,
            "second_verifications": 0,
            "second_acceptances": 0,
            "second_rejections": 0,
            "q1_tree_calls": 2,
            "q1_tree_nodes": 48,
            "q1_tree_target_rows": 48,
            "q1_tree_adaptive_budget": 1,
            "q1_tree_budget_probes": 2,
            "q1_tree_accepted": 3,
            "q1_block_calls": 0,
            "q1_block_suspended_lanes": 4,
        }
        log_decode_metrics(logger, 2, 0.1, stats)
        metrics = json.loads(stream.getvalue().split("generation_metrics ", 1)[1])
        self.assertEqual(metrics["pipeline_cycles"], 3)
        self.assertEqual(metrics["q1_tree_calls"], 2)
        self.assertEqual(metrics["q1_tree_nodes"], 48)
        self.assertEqual(metrics["q1_tree_target_rows"], 48)
        self.assertEqual(metrics["q1_tree_adaptive_budget"], 1)
        self.assertEqual(metrics["q1_tree_budget_probes"], 2)
        self.assertEqual(metrics["q1_tree_accepted"], 3)
        self.assertEqual(metrics["q1_block_calls"], 0)
        self.assertEqual(metrics["q1_block_suspended_lanes"], 4)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA decision readback")
class ChainDecisionTest(unittest.TestCase):
    def test_multi_chain_keeps_native_and_verifies_alternate(self):
        policy = EchoGreedyDecisionPolicy(
            2, "cuda", ngram=2, max_breadth=2,
            chain_depth=2, chain_branches=2, chain_logit_gap=1.0,
        )
        policy.automaton.seed_verified((1, 2, 3, 1, 2))
        lane = PipelineLane(stage=0, index=1, token=2, context=(1, 2))
        logits = torch.zeros((1, 10), device="cuda")
        logits[0, 4] = 10.0
        logits[0, 3] = 9.5
        batch = policy.queue(SimpleNamespace(next_token_logits=logits), {0: "q1"}, [lane])
        self.assertEqual(policy.read([lane], {0: "q1"}, batch), {0: [4]})
        self.assertEqual(lane.q1_alternates[0].token, 3)
        self.assertEqual(lane.q1_alternates[0].source, "history")
        lane.first_token = 4
        outcome = policy.resolve(
            lane, "final", [3], None,
            PipelineSchedule(stages=4, step_size=1, second_step=2, branch_width=2),
        )
        self.assertEqual(outcome.accepted_stage, 0)
        self.assertFalse(outcome.first_rejected)
        self.assertEqual(policy.multi_alternates_verified, 1)
        self.assertEqual(policy.multi_alternates_accepted, 1)

    def test_sparse_endpoint_rows_and_confidence_gate(self):
        policy = EchoGreedyDecisionPolicy(
            6, "cuda", ngram=2, max_breadth=2,
            chain_depth=3, chain_logit_gap=1.0,
        )
        policy.automaton.seed_verified((1, 2, 3, 1, 2, 3, 1, 2, 7))
        lanes = [PipelineLane(stage=0, index=1, token=0) for _ in range(6)]
        lanes[2].context = (1, 2)
        endpoints = {2: "q1", 5: "final"}
        logits = torch.zeros((2, 10), device="cuda")
        logits[0, 4] = 10.0
        logits[0, 3] = 9.5
        logits[1, 6] = 11.0
        batch = policy.queue(SimpleNamespace(next_token_logits=logits), endpoints, lanes)
        self.assertEqual(policy.read(lanes, endpoints, batch), {2: [3], 5: [6]})
        self.assertEqual(lanes[2].chain_suffix, (1, 2))
        self.assertEqual(lanes[2].chain_suffix_sources, ("history", "history"))
        self.assertEqual(lanes[2].chain_source, "history")
        self.assertTrue(lanes[2].chain_overrode_native)
        self.assertEqual(policy.chain_selected_override, 1)

        logits[0, 3] = 8.0
        batch = policy.queue(SimpleNamespace(next_token_logits=logits), endpoints, lanes)
        self.assertEqual(policy.read(lanes, endpoints, batch)[2], [4])
        self.assertEqual(lanes[2].chain_suffix, ())
        self.assertEqual(lanes[2].chain_suffix_sources, ())

    def test_final_verification_updates_only_confirmed_history(self):
        policy = EchoGreedyDecisionPolicy(
            2, "cuda", ngram=2, max_breadth=2, chain_depth=2,
        )
        policy.automaton.seed_verified((1, 2))
        lane = PipelineLane(
            stage=3, index=1, token=2, context=(1, 2),
            first_token=3, chain_selected=True,
            chain_source="history", chain_overrode_native=True,
            chain_native_token=4,
        )
        outcome = policy.resolve(
            lane, "final", [3], None,
            PipelineSchedule(stages=4, step_size=1, second_step=2),
        )
        self.assertEqual(outcome.accepted_stage, 0)
        self.assertEqual(policy.chain_accepted, 1)
        self.assertEqual(policy.chain_verified, 1)
        self.assertEqual(policy.chain_accepted_by_source["history"], 1)
        self.assertEqual(policy.chain_accepted_override, 1)
        self.assertEqual(policy.chain_override_native_would_accept, 0)
        self.assertEqual(policy.chain_override_counts_by_source["accepted"]["history"], 1)
        self.assertEqual(policy.automaton.chain((1, 2), 1), (3,))

    def test_zero_gap_preserves_native_argmax_on_tie(self):
        policy = EchoGreedyDecisionPolicy(
            1, "cuda", ngram=2, max_breadth=2,
            chain_depth=2, chain_logit_gap=0,
        )
        policy.automaton.seed_verified((1, 2, 3, 1, 2))
        lane = PipelineLane(stage=0, index=1, token=2, context=(1, 2))
        logits = torch.zeros((1, 10), device="cuda")
        logits[0, 3] = logits[0, 2] = 10.0
        batch = policy.queue(
            SimpleNamespace(next_token_logits=logits), {0: "q1"}, [lane]
        )
        self.assertEqual(policy.read([lane], {0: "q1"}, batch), {0: [2]})
        self.assertFalse(lane.chain_selected)

    def test_same_as_native_is_not_counted_as_override(self):
        policy = EchoGreedyDecisionPolicy(
            1, "cuda", ngram=2, max_breadth=2,
            chain_depth=2, chain_logit_gap=1.0,
        )
        policy.automaton.seed_verified((1, 2, 3, 1, 2))
        lane = PipelineLane(stage=0, index=1, token=2, context=(1, 2))
        logits = torch.zeros((1, 10), device="cuda")
        logits[0, 3] = 10.0
        batch = policy.queue(SimpleNamespace(next_token_logits=logits), {0: "q1"}, [lane])
        self.assertEqual(policy.read([lane], {0: "q1"}, batch), {0: [3]})
        self.assertTrue(lane.chain_selected)
        self.assertFalse(lane.chain_overrode_native)
        self.assertEqual(policy.chain_selected_by_source["history"], 1)
        self.assertEqual(policy.chain_selected_override, 0)

    def test_history_support_gate_blocks_single_prompt_hit(self):
        policy = EchoGreedyDecisionPolicy(
            1, "cuda", ngram=2, max_breadth=2,
            chain_depth=2, chain_logit_gap=1.0,
            history_min_support=2, history_min_agreement=0.75,
        )
        policy.automaton.seed_verified((1, 2, 3))
        lane = PipelineLane(stage=0, index=1, token=2, context=(1, 2))
        logits = torch.zeros((1, 10), device="cuda")
        logits[0, 4] = 10.0
        logits[0, 3] = 9.9
        batch = policy.queue(SimpleNamespace(next_token_logits=logits), {0: "q1"}, [lane])
        self.assertEqual(policy.read([lane], {0: "q1"}, batch), {0: [4]})
        self.assertFalse(lane.chain_selected)

    def test_source_specific_gap_allows_bonus_but_not_history_override(self):
        policy = EchoGreedyDecisionPolicy(
            1, "cuda", ngram=2, max_breadth=2,
            chain_depth=2, chain_logit_gap=1.0,
            history_min_support=2,
            history_logit_gap=0.0, bonus_logit_gap=0.25,
        )
        policy.automaton.seed_verified((1, 2, 3))
        policy.automaton.observe((1, 2), (3, 5))
        lane = PipelineLane(stage=0, index=1, token=2, context=(1, 2))
        logits = torch.zeros((1, 10), device="cuda")
        logits[0, 4] = 10.0
        logits[0, 3] = 9.9
        batch = policy.queue(SimpleNamespace(next_token_logits=logits), {0: "q1"}, [lane])
        self.assertEqual(policy.read([lane], {0: "q1"}, batch), {0: [3]})
        self.assertEqual(lane.chain_source, "bonus")
        self.assertTrue(lane.chain_overrode_native)


if __name__ == "__main__":
    unittest.main()
