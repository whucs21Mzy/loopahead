import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location(
    "matched_benchmark", Path(__file__).parents[1] / "scripts/run_matched_raven_ouro_3k.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


@pytest.mark.parametrize("model", ["raven", "ouro14"])
@pytest.mark.parametrize("arm", ["sglang", "loopspec", "fusion"])
def test_model_specific_configs_and_no_inherited_experiments(monkeypatch, model, arm):
    monkeypatch.setenv("LOOPSPEC_RAVEN_ORDINARY_COALESCED_PASSES", "4")
    monkeypatch.setenv("LOOPSPEC_Q1_BLOCK_FINAL_PARENT_UNSAFE_COMMIT", "1")
    monkeypatch.setenv("HTTPS_PROXY", "http://example.invalid:9")
    mode, env, opts = bench.arm_spec(model, arm)
    assert "HTTPS_PROXY" not in env
    assert "LOOPSPEC_Q1_BLOCK_FINAL_PARENT_UNSAFE_COMMIT" not in env
    assert "--disable-decode-cuda-graph" not in opts
    assert "--model-total-ut-steps" not in opts
    assert opts[opts.index("--model-dtype") + 1] == "bfloat16"
    if arm != "fusion":
        assert "LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE" not in env
        assert "LOOPSPEC_Q1_TREE_REBALANCE16" not in env
    elif model == "raven":
        assert mode == "online16"
        assert env["LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS"] == "full"
        assert env["LOOPSPEC_RAVEN_ORDINARY_COALESCED_PASSES"] == "0"
        assert env["LOOPSPEC_RAVEN_ORDINARY_CAUSAL_ROWS"] == "0"
        assert "--raven-parallel-tree" in opts
        assert "--block-bonus-prefetch" not in opts
    else:
        assert mode == "online16commitlogits"
        assert env["LOOPSPEC_Q1_BLOCK_CAUSAL_GRAPH"] == "1"
        assert env["LOOPSPEC_Q1_BLOCK_STAGGERED"] == "1"


def test_failed_or_short_request_not_in_3k_comparison_and_missing_cycles_are_null(tmp_path):
    for gpu, state, length in [(6, "complete", 3072), (8, "failed", 3072), (9, "complete", 512)]:
        path = tmp_path / "ouro14" / f"gpu{gpu}" / "arithmetic" / "sglang"
        mode = path / "native_sglang"
        mode.mkdir(parents=True)
        (path / "status.json").write_text(json.dumps({"gpu": gpu, "state": state,
                                                    "mode": "native_sglang"}))
        (mode / "requests.json").write_text(json.dumps([{
            "full_length": True, "output_ids": [1] * length,
            "round": 0, "prompt_id": 0, "length": 3072,
            "metrics": {"decode_tokens": 3071, "decode_seconds": 10}}]))
    bench.summarize(tmp_path)
    report = json.loads((tmp_path / "comparison.json").read_text())
    group = next(g for g in report["groups"] if g["model"] == "ouro14" and
                 g["suite"] == "arithmetic" and g["arm"] == "sglang")
    assert group["valid_requests"] == 1
    assert group["decode_tok_s"] == 307.1
    assert group["mean_pipeline_cycles"] is None


def test_2k_command_length_memory_and_full_request_validation(tmp_path, monkeypatch):
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        out = Path(command[command.index("--output") + 1]) / "online16"
        out.mkdir()
        (out / "requests.json").write_text(json.dumps([
            {"completion_tokens": 2048, "output_ids": [1] * 2048} for _ in range(2)]))
        (out / "server.log").write_text("")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    status = bench.run_suite(tmp_path, 9, "raven", "fusion", "arithmetic",
                            length=2048, mem_fraction=0.84)
    command = captured["command"]
    assert command[command.index("--lengths") + 1] == "2048"
    assert command[command.index("--mem-fraction-static") + 1] == "0.84"
    assert status["state"] == "complete"
    assert status["full_requests"] == 2


def test_2k_summary_reads_length_from_manifest(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"output_tokens": 2048}))
    path = tmp_path / "raven" / "gpu9" / "arithmetic" / "fusion"
    mode = path / "online16"
    mode.mkdir(parents=True)
    (path / "status.json").write_text(json.dumps({"gpu": 9, "state": "complete",
                                                "mode": "online16"}))
    (mode / "requests.json").write_text(json.dumps([{
        "full_length": True, "output_ids": [1] * 2048, "length": 2048,
        "round": 0, "prompt_id": 0,
        "metrics": {"decode_tokens": 2047, "decode_seconds": 20, "pipeline_cycles": 600}}]))
    bench.summarize(tmp_path)
    report = json.loads((tmp_path / "comparison.json").read_text())
    group = next(g for g in report["groups"] if g["model"] == "raven" and
                 g["suite"] == "arithmetic" and g["arm"] == "fusion")
    assert report["output_tokens"] == 2048
    assert group["valid_requests"] == 1
    assert group["decode_tok_s"] == 102.35
    assert group["mean_pipeline_cycles"] == 600
