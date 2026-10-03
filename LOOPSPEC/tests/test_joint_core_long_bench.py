import importlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("benchmark_joint_core_long")


def test_long_suite_has_balanced_distinct_tasks_and_controls(module):
    assert [case["suite"] for case in module.CASES] == ["arithmetic"] * 2 + ["mixed"] * 2
    assert len({case["name"] for case in module.CASES}) == 4
    assert [spec["name"] for spec in module.arms()][:3] == ["loopspec", "loopspec_k", "joint_k_longest"]
    assert all(not spec.get("forced") for spec in module.arms())
    assert all(spec['mem_fraction_static'] == 0.70 for spec in module.arms())
    assert module.CASES[0]["expected"] == [1324 - 504 * 1.25 - 94]
    assert module.CASES[1]["expected"] == [8000 - 1080 * 3 - 4 * 6 * 25 - 800]


def test_long_defaults_remain_overridable_and_use_frozen_runner(module, monkeypatch):
    runner = Mock()
    monkeypatch.setattr(module, "run_matched", runner)
    module.main(["--root", "result", "--cap", "768", "--ids", "1,3"])
    args, kwargs = runner.call_args
    assert args[0][:4] == ["--cap", "1024", "--ids", "0,1,2,3"]
    assert args[0][-4:] == ["--cap", "768", "--ids", "1,3"]
    assert kwargs["manifest_builder"] is module.make_manifests
    assert kwargs["arm_builder"] is module.arms


def test_tile_candidates_use_matched_arenas_and_base_budget(module):
    arms = {spec["name"]: spec for spec in module.arms()}
    for suffix, mode in (("control", "off"), ("cap", "cap"), ("fill", "fill")):
        spec = arms["joint_tile_" + suffix]
        assert (spec["nodes"], spec["mode"], spec["depth"], spec["reserve"]) == (12, "online12", 6, 2)
        assert spec["env"]["LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS"] == "1,4,8,12"
        assert spec["env"]["LOOPSPEC_RAVEN_JOINT_Q1_K_MAX_NORMAL"] == "12"
        assert spec["env"]["LOOPSPEC_RAVEN_JOINT_Q1_BASE_BUDGET"] == "8"
        assert spec["env"]["LOOPSPEC_RAVEN_JOINT_Q1_TILE_BUDGET"] == mode


def test_long_manifests_preserve_template_exactly_and_model_eos(module, tmp_path):
    model_root = tmp_path / "models"
    for folder in ("huginn-0125", "Ouro-1.4B"):
        path = model_root / folder
        path.mkdir(parents=True)
        (path / "config.json").write_text(json.dumps({"eos_token_id": 11}))
    (model_root / "huginn-0125" / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [12, 13]}))
    root = tmp_path / "result"
    root.mkdir()
    tokenizer = Mock(unk_token_id=99)
    tokenizer.apply_chat_template.side_effect = lambda messages, **kw: "BOS\\n" + messages[-1]["content"] + "\nGEN"
    tokenizer.encode.return_value = [1, 2, 3]
    tokenizer.convert_tokens_to_ids.return_value = 14
    loader = Mock(return_value=tokenizer)
    module.make_manifests(root, tokenizer_loader=loader, model_root=model_root)
    raven = json.loads((root / "raven_prompts.json").read_text())
    ouro = json.loads((root / "ouro_prompts.json").read_text())
    assert len(raven) == len(ouro) == 4
    assert raven[0]["text"].startswith("BOS\\n")
    assert raven[0]["template_variant"] == "official_exact"
    assert raven[0]["eos_token_ids"] == [12, 13]
    assert ouro[0]["eos_token_ids"] == [11, 14]
    assert raven[0]["official_literal_backslash_n_count"] == 1
    assert raven[0]["official_actual_newline_count"] == 1
    assert all(call.kwargs["add_special_tokens"] is False for call in tokenizer.encode.call_args_list)
    assert all(call.kwargs == {"local_files_only": True, "trust_remote_code": True}
               for call in loader.call_args_list)


def test_long_arm_selection_always_keeps_both_fresh_controls(module):
    from benchmark_q1_tail_sources import select_arms
    selected = select_arms("joint_k_longest", arm_builder=module.arms)
    assert [spec["name"] for spec in selected] == ["loopspec", "loopspec_k", "joint_k_longest"]
