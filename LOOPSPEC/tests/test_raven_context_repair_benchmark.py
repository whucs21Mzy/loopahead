"""Raven tree-only allocation A/B must not inherit Ouro execution settings."""
import importlib
import json
from pathlib import Path
import sys

import pytest


@pytest.fixture
def benchmark():
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    return importlib.import_module("benchmark_raven_context_repair")


def changed_env(left, right):
    return {key for key in left.keys() | right.keys() if left.get(key) != right.get(key)}


def test_raven_graph_and_final_authority_are_preserved(benchmark):
    for spec in benchmark.arms():
        assert spec["K"] == 8
        assert not spec.get("q1_only") and not spec.get("forced")
        assert not any(key.startswith("LOOPSPEC_OURO_") for key in spec["env"])
        assert spec["mem_fraction_static"] == 0.70
        if spec["arm"] != "fusion":
            continue
        assert "commit" not in spec["mode"]
        assert spec["env"]["LOOPSPEC_RAVEN_JOINT_Q1_CORE"] == "joined"
        assert spec["env"]["LOOPSPEC_RAVEN_JOINT_Q1_K"] == "1"
        assert spec["env"]["LOOPSPEC_RAVEN_JOINT_Q1_POST"] == "1"
        assert spec["env"]["LOOPSPEC_Q1_TREE_BONUS_PROBE"] == "0"
        assert spec["env"]["LOOPSPEC_Q1_TREE_TAIL_BRIDGE_NODES"] == "0"
        assert spec["updates"] == "q1" and spec["gate"] == 2


@pytest.mark.parametrize("left,right", [("uniform8_b3", "shallow8_b3"),
    ("uniform8_b3", "repair8_tail1"), ("uniform16_b3", "repair16_tail2")])
def test_equal_budget_policy_changes_are_isolated(benchmark, left, right):
    specs = {spec["name"]: spec for spec in benchmark.arms()}
    a, b = specs[left], specs[right]
    assert {key:value for key,value in a.items() if key not in ("name", "env")} == {
        key:value for key,value in b.items() if key not in ("name", "env")}
    assert changed_env(a["env"], b["env"]) == {"LOOPSPEC_Q1_TREE_RESERVE_POLICY"}


@pytest.mark.parametrize("left,right", [("repair8_all", "repair8_tail1"),
    ("repair16_all", "repair16_tail2")])
def test_context_gate_only_changes_third_candidate_evidence(benchmark, left, right):
    specs = {spec["name"]: spec for spec in benchmark.arms()}
    assert changed_env(specs[left]["env"], specs[right]["env"]) == {
        "LOOPSPEC_Q1_TREE_REPAIR_MIN_TAIL"}


def test_repair_bundle_fits_remaining_spine_budget(benchmark):
    for spec in benchmark.arms():
        if spec["env"].get("LOOPSPEC_Q1_TREE_RESERVE_POLICY") != "context_repair":
            continue
        span = int(spec["env"]["LOOPSPEC_Q1_TREE_REPAIR_SPAN"])
        assert span <= spec["nodes"] - spec["depth"]
        assert 0 <= int(spec["env"]["LOOPSPEC_Q1_TREE_REPAIR_MIN_TAIL"]) < span
        assert spec["env"]["LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS"] == (
            "1,4,8" if spec["nodes"] == 8 else "1,4,8,16")


def test_timing_toggle_does_not_change_algorithm(benchmark):
    diagnostic, timing = benchmark.arms(), benchmark.arms(timing_only=True)
    for a, b in zip(diagnostic, timing):
        assert a["name"] == b["name"]
        expected = ({"LOOPSPEC_Q1_TREE_STRUCTURE_LEDGER", "LOOPSPEC_Q1_TREE_SURVIVAL_RECORDS"}
            if a["arm"] == "fusion" else set())
        assert changed_env(a["env"], b["env"]) == expected


def test_command_uses_corrected_raven_not_ouro(benchmark, tmp_path):
    from benchmark_chat_exploration import build_command
    (tmp_path / "raven_prompts.json").write_text(json.dumps([{"eos_token_ids": [3]}]))
    spec = next(spec for spec in benchmark.arms() if spec["name"] == "repair8_tail1")
    command, env, mode, _ = build_command(tmp_path, tmp_path / "out", 8,
        benchmark.FAMILY, spec, rounds=2, ids=[0], cap=384)
    assert "models/huginn-0125" in command and "models/Ouro-1.4B" not in command
    assert "--raven-parallel-tree" in command and "--deterministic-inference" in command
    assert "--respect-eos" in command and "--q1-only" not in command
    assert env["LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE"] == "1"
    assert env["LOOPSPEC_RAVEN_ORDINARY_CORE_K"] == "1"
    assert env["LOOPSPEC_RAVEN_POSITION_SEED"] == "0"
    assert mode == "online8"


def test_root_only_chains_do_not_inflate_draft_survival(benchmark):
    cohorts = [dict(path_tokens=[1], final_nodes=1),
        dict(path_tokens=[1,2,3], final_nodes=3),
        dict(path_tokens=[1,2,3], final_nodes=2),
        dict(path_tokens=[1,2,3,4], final_nodes=0)]
    quality = benchmark.rooted_draft_quality([dict(metrics=dict(q1_tree_survival_records=cohorts))])
    assert quality["cohorts"] == 4 and quality["roots_survived"] == 3
    assert quality["valid_root_guessed_inputs"] == 4 and quality["final_guessed_inputs"] == 3
    assert quality["conditional_guessed_input_survival"] == .75
    assert quality["valid_root_nontrivial_chains"] == 2
    assert quality["conditional_nontrivial_chain_survival"] == .5


@pytest.mark.parametrize("records", [[], [dict(metrics={})]])
def test_absent_structural_records_are_not_zero_survival(benchmark, records):
    quality = benchmark.rooted_draft_quality(records)
    assert quality["conditional_guessed_input_survival"] is None
    assert quality["conditional_nontrivial_chain_survival"] is None
