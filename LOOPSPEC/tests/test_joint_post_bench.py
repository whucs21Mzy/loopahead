import importlib
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("benchmark_joint_post")


def test_matched_arenas_and_fixed_tree_settings(module):
    specs = {spec["name"]: spec for spec in module.arms()}
    assert list(specs) == ["loopspec", "loopspec_k", "joint_post_off", "joint_post_on", "joint_post_bulk",
                           "joint_post_check", "joint_post_bulk_check"]
    assert all(spec["mem_fraction_static"] == 0.70 for spec in specs.values())
    off, on, check = (specs[name] for name in ("joint_post_off", "joint_post_on", "joint_post_check"))
    assert {key: value for key, value in off.items() if key not in ("name", "env")} == {
        key: value for key, value in on.items() if key not in ("name", "env")}
    assert on["env"] == {**off["env"], "LOOPSPEC_RAVEN_JOINT_Q1_POST": "1"}
    assert check["env"] == {**on["env"], "LOOPSPEC_RAVEN_JOINT_Q1_POST_CHECK": "1"}
    assert specs["joint_post_bulk"]["env"] == {
        **on["env"], "LOOPSPEC_RAVEN_Q1_BULK_MATERIALIZE": "1"}
    assert specs["joint_post_bulk_check"]["env"] == {
        **check["env"], "LOOPSPEC_RAVEN_Q1_BULK_MATERIALIZE": "1"}
    assert all(spec["env"]["LOOPSPEC_RAVEN_Q1_BULK_MATERIALIZE"] == "0"
               for name, spec in specs.items() if "bulk" not in name)
    assert (on["nodes"], on["depth"], on["reserve"], on["gate"], on["K"], on["warmup"]) == (8, 6, 2, 2, 8, 32)
    for spec in (off, on, check):
        env = spec["env"]
        assert env["LOOPSPEC_RAVEN_JOINT_Q1_POST_CAPTURE"] == "1"
        assert env["LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS"] == "1,4,8"
        assert env["LOOPSPEC_RAVEN_JOINT_Q1_CORE"] == "joined"
        assert env["LOOPSPEC_RAVEN_JOINT_Q1_K"] == "1"
        assert env["LOOPSPEC_RAVEN_ORDINARY_CORE_K"] == "1"
        assert env["LOOPSPEC_Q1_TREE_SUFFIX_LONGEST"] == "1"
        assert env["LOOPSPEC_RAVEN_JOINT_Q1_TILE_BUDGET"] == "off"
        assert env["LOOPSPEC_Q1_TREE_BONUS_PROBE"] == "0"
        assert not spec.get("forced")


def test_selection_always_adds_fresh_baselines(module):
    from benchmark_q1_tail_sources import select_arms
    assert [spec["name"] for spec in select_arms("joint_post_check", arm_builder=module.arms)] == [
        "loopspec", "loopspec_k", "joint_post_check"]


def test_normal_defaults_do_not_include_timing_diagnostic(module, monkeypatch):
    runner = Mock()
    monkeypatch.setattr(module, "run_matched", runner)
    module.main(["--root", "result"])
    args, kwargs = runner.call_args
    assert args[0] == ["--cap", "384", "--ids", "0,1,2,3,4,5,6,7", "--arms",
                       "joint_post_off,joint_post_on,joint_post_bulk", "--root", "result"]
    assert kwargs["manifest_builder"] is None
    assert kwargs["report_builder"] is module.summarize
    assert kwargs["family"] == "raven_joint_post_normal"


def test_long_clean_is_explicit_quality_screen_and_defaults_overridable(module, monkeypatch):
    runner = Mock()
    monkeypatch.setattr(module, "run_matched", runner)
    module.main(["--root", "result", "--suite", "long_clean", "--cap", "512", "--ids", "0,1"])
    args, kwargs = runner.call_args
    assert args[0][:4] == ["--cap", "768", "--ids", "0,1,2,3"]
    assert args[0][-4:] == ["--cap", "512", "--ids", "0,1"]
    assert "--suite" not in args[0]
    assert kwargs["manifest_builder"] is module.long_clean_manifests
    assert kwargs["report_builder"] is module.summarize_long_clean
    assert "quality screen" in kwargs["scope"]


def summarize_stub(module, monkeypatch, name, metrics, *, eligible=True):
    spec = next(spec for spec in module.arms() if spec["name"] == name)
    report = {"spec": spec, "name": name, "eligible": eligible,
              "timing_eligible": eligible, "notes": [], "parity_exact": eligible}
    parent = Mock(return_value=report)
    monkeypatch.setattr(module, "previous_summary", parent)
    records = [{"round": index, "prompt_id": 2, "metrics": values}
               for index, values in enumerate(metrics)]
    result = module.summarize({"spec": spec}, records, None, cap=384)
    assert parent.call_count == 1
    return result


def test_post_metrics_sum_counts_but_max_errors(module, monkeypatch):
    report = summarize_stub(module, monkeypatch, "joint_post_on", [
        {"joint_post_calls": 2, "joint_post_graph_launches": 2, "joint_post_logits_max_error": 0.1},
        {"joint_post_calls": 3, "joint_post_graph_launches": 3, "joint_post_logits_max_error": 0.2}])
    assert report["joint_post"] == {"joint_post_calls": 5, "joint_post_graph_launches": 5,
                                     "joint_post_logits_max_error": 0.2}
    assert report["eligible"] and report["timing_eligible"]
    assert report["joint_post_requests"][1]["round"] == 1
    assert report["joint_post_check_exact"] is None


@pytest.mark.parametrize("name", ["loopspec", "loopspec_k", "joint_post_off"])
def test_control_does_not_require_merge_execution(module, monkeypatch, name):
    report = summarize_stub(module, monkeypatch, name, [{}])
    assert report["eligible"] and report["timing_eligible"]


def test_requested_but_unused_merge_is_invalid(module, monkeypatch):
    report = summarize_stub(module, monkeypatch, "joint_post_on", [{"joint_post_calls": 0}])
    assert not report["eligible"] and not report["timing_eligible"]


def test_diagnostic_exact_check_is_never_timing_eligible(module, monkeypatch):
    report = summarize_stub(module, monkeypatch, "joint_post_check", [{
        "joint_post_calls": 3, "joint_post_checks": 3,
        "joint_post_logits_max_error": 0, "joint_post_kv_max_error": 0}])
    assert report["eligible"] and report["joint_post_check_exact"]
    assert not report["timing_eligible"]


@pytest.mark.parametrize("patch", [
    {"joint_post_checks": 0}, {"joint_post_logits_max_error": 0.001},
    {"joint_post_kv_max_error": float("inf")}, {"joint_post_kv_max_error": float("nan")},
    {"joint_post_hidden_max_error": 0.001}, {"joint_post_kv_max_error": None}])
def test_diagnostic_rejects_missing_unused_or_inexact_checks(module, monkeypatch, patch):
    metrics = {"joint_post_calls": 2, "joint_post_checks": 2,
               "joint_post_logits_max_error": 0, "joint_post_kv_max_error": 0, **patch}
    metrics = {key: value for key, value in metrics.items() if value is not None}
    report = summarize_stub(module, monkeypatch, "joint_post_check", [metrics])
    assert not report["eligible"] and not report["timing_eligible"]
    assert not report["joint_post_check_exact"]


def test_parent_parity_failure_cannot_be_overridden_by_post_success(module, monkeypatch):
    report = summarize_stub(module, monkeypatch, "joint_post_check", [{
        "joint_post_calls": 1, "joint_post_checks": 1,
        "joint_post_logits_max_error": 0, "joint_post_kv_max_error": 0}], eligible=False)
    assert report["joint_post_check_exact"]
    assert not report["eligible"] and not report["timing_eligible"]


def test_diagnostic_cannot_hide_nan_in_later_request(module, monkeypatch):
    good = {"joint_post_calls": 1, "joint_post_checks": 1,
            "joint_post_logits_max_error": 0, "joint_post_kv_max_error": 0}
    bad = {**good, "joint_post_kv_max_error": float("nan")}
    report = summarize_stub(module, monkeypatch, "joint_post_check", [good, bad])
    assert not report["eligible"] and not report["joint_post_check_exact"]


def test_diagnostic_cannot_hide_missing_error_in_later_checked_request(module, monkeypatch):
    good = {"joint_post_calls": 1, "joint_post_checks": 1,
            "joint_post_logits_max_error": 0, "joint_post_kv_max_error": 0}
    bad = {key: value for key, value in good.items() if key != "joint_post_kv_max_error"}
    report = summarize_stub(module, monkeypatch, "joint_post_check", [good, bad])
    assert not report["eligible"] and not report["joint_post_check_exact"]


def test_bulk_counters_are_summed_and_preserved_per_request(module, monkeypatch):
    counters = {"joint_post_calls": 3, "q1_materialize_role_calls": 2,
                "q1_materialize_role_rows": 8, "q1_materialize_path_nodes": 4,
                "q1_materialize_state_calls": 1, "q1_materialize_state_rows": 4,
                "q1_materialize_metadata_uploads": 2}
    report = summarize_stub(module, monkeypatch, "joint_post_bulk", [counters, counters])
    assert report["eligible"] and report["timing_eligible"]
    assert report["q1_materialize"] == {
        key: 2 * value for key, value in counters.items() if key.startswith("q1_materialize_")}
    assert report["joint_post_requests"][1]["metrics"]["q1_materialize_role_rows"] == 8


@pytest.mark.parametrize("counters", [
    {}, {"q1_materialize_role_calls": 1}, {"q1_materialize_state_calls": 1},
    {"q1_materialize_role_calls": 0, "q1_materialize_state_calls": 1}])
def test_bulk_requires_both_paths_to_execute(module, monkeypatch, counters):
    report = summarize_stub(module, monkeypatch, "joint_post_bulk", [{"joint_post_calls": 2, **counters}])
    assert not report["eligible"] and not report["timing_eligible"]


def test_bulk_diagnostic_retains_correctness_but_excludes_timing(module, monkeypatch):
    report = summarize_stub(module, monkeypatch, "joint_post_bulk_check", [{
        "joint_post_calls": 1, "joint_post_checks": 1,
        "joint_post_logits_max_error": 0, "joint_post_kv_max_error": 0,
        "q1_materialize_role_calls": 1, "q1_materialize_state_calls": 1}])
    assert report["eligible"] and report["joint_post_check_exact"]
    assert not report["timing_eligible"]
