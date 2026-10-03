import importlib
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("benchmark_joint_core_long_clean")


def test_clean_suite_is_finite_balanced_and_arithmetic_is_correct(module):
    assert [case["suite"] for case in module.CASES] == ["arithmetic"] * 2 + ["mixed"] * 2
    assert len({case["name"] for case in module.CASES}) == 4
    assert module.CASES[0]["expected"] == [(16 - 3 - 4) * 2, 8 * 6 - 30 - 6]
    assert module.CASES[1]["expected"] == [12 * 5 + 20 - 35, (4 * 12 + 8) // 8]
    assert all("quality_screen" in case for case in module.CASES)
    assert "at most 300 words" in module.CASES[3]["question"]


def test_clean_defaults_select_only_two_baselines_but_allow_fusion(module, monkeypatch):
    runner = Mock()
    monkeypatch.setattr(module, "run_matched", runner)
    module.main(["--root", "result"])
    args, kwargs = runner.call_args
    assert args[0] == ["--cap", "768", "--ids", "0,1,2,3", "--arms", "loopspec", "--root", "result"]
    assert kwargs["manifest_builder"] is module.make_manifests
    from benchmark_q1_tail_sources import select_arms
    baseline = select_arms("loopspec", arm_builder=module.arms)
    assert [spec["name"] for spec in baseline] == ["loopspec", "loopspec_k"]
    fusion = select_arms("joint_k_longest,joint_tile_cap", arm_builder=module.arms)
    assert [spec["name"] for spec in fusion] == ["loopspec", "loopspec_k", "joint_k_longest", "joint_tile_cap"]


def test_clean_renderer_reuses_official_template_and_only_changes_cases(module, monkeypatch, tmp_path):
    renderer = Mock()
    monkeypatch.setattr(module, "render_manifests", renderer)
    loader = Mock()
    module.make_manifests(tmp_path, tokenizer_loader=loader)
    renderer.assert_called_once_with(tmp_path, cases=module.CASES, tokenizer_loader=loader)


def test_simple_pair_answers_fit_existing_conservative_scorer(module):
    from raven_chat_quality import answer_quality
    assert answer_quality("Final answer: 18, 12", module.CASES[0]["expected"])["answer_status"] == "correct"
    assert answer_quality("Final answer: 45, 7", module.CASES[1]["expected"])["answer_status"] == "correct"
