"""CPU-only tests: no model imports, GPU queries, or benchmark subprocesses."""
import copy
import importlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
bench = importlib.import_module("benchmark_q1_tail_sources")


def test_fixed_schedule_and_bounded_tail_without_extra_model_forward():
    choices = bench.arms()
    assert [spec["name"] for spec in choices] == [
        "loopspec", "tree_only", "old_tail_bridge", "tail_history", "tail_hybrid", "tail_q1_local", "tail_history_strict"]
    for spec in choices:
        assert spec["K"] == 8
        assert spec["mode"] == "online16"
        assert (spec["nodes"], spec["depth"], spec["gate"], spec["warmup"]) == (16, 14, 2, 32)
        assert spec["env"]["LOOPSPEC_Q1_TREE_CONTINUOUS_LEDGER"] == "1"
        if spec["arm"] == "fusion":
            assert spec["updates"] == "q1"
            assert spec["env"]["LOOPSPEC_Q1_TREE_BONUS_PROBE"] == "0"
    for spec in choices[2:]:
        assert spec["env"]["LOOPSPEC_Q1_TREE_TAIL_BRIDGE_NODES"] == "4"
        assert spec["env"]["LOOPSPEC_Q1_TREE_TAIL_BRIDGE_MIN_PATH"] == "3"
    assert choices[2]["env"]["LOOPSPEC_Q1_TREE_TAIL_SOURCE"] == "off"
    assert choices[3]["env"]["LOOPSPEC_Q1_TREE_TAIL_SOURCE"] == "history"
    assert choices[4]["env"]["LOOPSPEC_Q1_TREE_TAIL_SOURCE"] == "hybrid"
    assert choices[5]["env"]["LOOPSPEC_Q1_TREE_TAIL_SOURCE"] == "q1_local"
    assert choices[6]["env"]["LOOPSPEC_Q1_TREE_TAIL_SOURCE_MIN_SUFFIX"] == "3"
    assert choices[6]["env"]["LOOPSPEC_Q1_TREE_TAIL_SOURCE_MIN_SUPPORT"] == "2"


def test_arm_selection_always_fresh_control_and_independent_environment():
    selected = bench.select_arms("tail_hybrid,tree_only", reverse=True)
    assert [spec["name"] for spec in selected] == ["loopspec", "tail_hybrid", "tree_only"]
    selected[1]["env"]["LOOPSPEC_Q1_TREE_TAIL_SOURCE"] = "changed"
    assert bench.arms()[4]["env"]["LOOPSPEC_Q1_TREE_TAIL_SOURCE"] == "hybrid"
    with pytest.raises(ValueError, match="unknown arms"):
        bench.select_arms("typo")


@pytest.mark.parametrize("gpu", [0, 1, 2, 3, 4, 5, 7, 8, 9])
def test_all_authorized_physical_cards_keep_raven_k8(gpu):
    args = bench.parse_args(["--root", "/tmp/unused", "--gpu", str(gpu)])
    assert args.gpu == gpu and args.ids == [2, 3, 6]
    assert all(spec["K"] == 8 for spec in args.specs)


@pytest.mark.parametrize("extra", [["--gpu", "6"], ["--gpu", "10"],
    ["--rounds", "0"], ["--cap", "0"], ["--ids", "2,2"], ["--ids", "-1"],
    ["--ids", ""], ["--arms", "unknown"]])
def test_bad_cli_rejected_before_any_work(extra):
    with pytest.raises(SystemExit):
        bench.parse_args(["--root", "/tmp/unused", *extra])


def row(round_number=0, ids=(10, 11)):
    return dict(round=round_number, prompt_id=2, prompt_token_ids=[7], output_ids=list(ids),
        finish_reason={"type": "stop"}, metrics={
            "decode_tokens": 1, "decode_seconds": 0.5, "pipeline_cycles": 2,
            "q1_tree_continuous_committed_positions": 1,
            "q1_tree_continuous_confirmed_positions": 1,
            "q1_tree_continuous_confirmed_run_tokens_ge3": 0,
            "q1_tree_coverage_tail_source_calls": 2,
            "q1_total_target_rows": 4, "q1_total_forward_passes": 1})


def test_summary_aggregates_source_work_and_compares_every_round():
    records = [row(0), row(1)]
    status = dict(spec=bench.arms()[3], gpu=0, eligible=True, records_complete=True)
    result = bench.summarize(status, records, copy.deepcopy(records), cap=384)
    assert result["eligible"] and result["parity_exact"]
    assert result["tok_s"] == 2
    assert result["totals"]["pipeline_cycles"] == 4
    assert result["totals"]["q1_total_target_rows"] == 8
    assert result["source_counters"]["q1_tree_coverage_tail_source_calls"] == 4
    assert result["continuous_ratios"]["confirmed_ratio"] == 1
    mismatch = [row(0, (10, 12)), row(1)]
    result = bench.summarize(status, records, mismatch, cap=384)
    assert not result["eligible"] and not result["parity_exact"]


def test_dry_run_never_queries_hardware_or_runs_model(tmp_path, monkeypatch):
    root = tmp_path / "dryrun"
    def forbidden(*args, **kwargs):
        pytest.fail("dry run attempted hardware/model work")
    monkeypatch.setattr(bench, "run_one", forbidden)
    bench.main(["--root", str(root), "--gpu", "0", "--dry-run",
                "--arms", "tail_hybrid", "--require-idle-before-arm"])
    manifest = json.loads((root / "manifest.json").read_text())
    commands = json.loads((root / "dry_run_commands.json").read_text())
    assert manifest["dry_run"] and manifest["normal_eos"]
    assert [record["name"] for record in commands] == ["loopspec", "tail_hybrid"]
    assert all("--respect-eos" in record["command"] for record in commands)
    assert commands[1]["explicit_env"]["LOOPSPEC_Q1_TREE_TAIL_SOURCE"] == "hybrid"
    assert manifest["gpu"] == 0
    assert (root / "source.tar.gz").is_file()
    assert not (root / "complete.json").exists()
