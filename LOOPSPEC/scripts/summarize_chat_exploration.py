"""Offline, auditable comparison of the bounded official-chat experiments.

Does not mutate raw reports or infer accuracy from intermediate numbers.
Repeated n-grams may be legitimate code; preserve their ratio, not a verdict.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from benchmark_chat_exploration import write_json
from raven_chat_quality import answer_quality
from run_raven_parity_short import first_difference


def final_quality(text, expected):
    if expected is None:
        return {"answer_status": "not_scored"}
    original = answer_quality(text, expected)
    if original["answer_status"] != "unparsed":
        return original
    # Only explicit final markers / final boxed answers, never reasoning math.
    markers = list(re.finditer(r"final\s+answer\s*:\s*([^\n]*)", text, re.I))
    boxes = re.findall(r"\\boxed\{([^{}]*)\}", text)
    raw = markers[-1].group(1) if markers else boxes[-1] if boxes else None
    if raw is None or len(expected) != 1:
        return original
    value = raw.replace("**", "").strip().rstrip(".")
    value = re.sub(r"^\\boxed\{([^{}]*)\}$", r"\1", value)
    value = value.strip("$ ")
    if not re.fullmatch(r"-?(?:\d+|\d{1,3}(?:,\s?\d{3})+)", value):
        return original
    parsed = [int(value.replace(",", "").replace(" ", ""))]
    return {**original, "parsed_final_answer": parsed,
            "answer_status": "correct" if parsed == expected else "incorrect",
            "parser": "explicit_final_currency_or_box_only"}


def summarize(status, cases):
    records = status.get("requests", [])
    summary = {k: status.get(k) for k in ("gpu", "family", "phase", "state", "returncode",
              "tok_s", "natural_eos_tok_s", "mean_cycles", "parity_exact", "eligible",
              "natural_stop_requests", "length_limited_requests")}
    summary["name"] = status["spec"]["name"]
    summary["spec"] = status["spec"]
    total = lambda key: sum(r["metrics"].get(key, 0) for r in records)
    for key in ("recurrent_rows", "q1_tree_calls", "q1_tree_nodes", "q1_tree_target_rows",
                "q1_tree_accepted", "q1_tree_parent_q1_selected", "q1_tree_reused_rows",
                "ordinary_q1_topk_rows", "ordinary_q2_topk_rows", "ordinary_q2_topk_changed_rows",
                "q1_tree_branch_overlay_hits", "q1_block_calls", "q1_block_accepted",
                "raven_block_target_core_rows", "ordinary_core_graph_launches",
                "q1_tree_skipped_prefix_gap", "ordinary_q2_overlay_descendant_rows",
                "raven_ordinary_two_windows", "raven_ordinary_two_readbacks_saved"):
        summary[key] = total(key)
    calls = total("q1_tree_calls")
    summary["mean_q1_accepted_including_root"] = total("q1_tree_accepted")/calls if calls else None
    summary["parent_selected_per_completed_tree"] = total("q1_tree_parent_q1_selected")/calls if calls else None
    # Raven tree uses K complete core recurrences per captured (padded) row.
    # This row proxy is not FLOPs or GPU duration. Ordinary rows are measured.
    summary["tree_core_rows_estimate"] = total("q1_tree_target_rows")*status["spec"]["K"]
    summary["ordinary_plus_tree_core_rows_estimate"] = total("recurrent_rows")+summary["tree_core_rows_estimate"]
    summary["post_chat_stop_tokens"] = sum(r.get("post_chat_stop_tokens", 0) for r in records)
    summary["generated_tokens"] = sum(r["output_tokens"] for r in records)
    summary["suites"] = {}
    summary["quality"] = {}
    summary["per_prompt"] = []
    for suite in ("arithmetic", "mixed"):
        rows = [r for r in records if r["suite"] == suite]
        seconds = sum(r["metrics"]["decode_seconds"] for r in rows)
        summary["suites"][suite] = {
            "requests": len(rows), "tok_s": sum(r["metrics"]["decode_tokens"] for r in rows)/seconds if seconds else None,
            "mean_cycles": sum(r["metrics"].get("pipeline_cycles", 0) for r in rows)/len(rows) if rows else None}
    for row in records:
        quality = final_quality(row["text"], cases[row["prompt_id"]]["expected"])
        key = quality["answer_status"]
        summary["quality"][key] = summary["quality"].get(key, 0)+1
        summary["per_prompt"].append({k: row[k] for k in
            ("prompt_id", "round", "name", "output_tokens", "natural_stop", "first_difference", "repeated_8gram_fraction")}
            | {"quality": quality})
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    cases = json.loads((root/"cases.json").read_text())
    summaries, pending, statuses = [], [], []
    for path in sorted(root.glob("gpu*/**/status.json")):
        status = json.loads(path.read_text())
        if status.get("state") == "running":
            pending.append(str(path.relative_to(root)))
            continue
        summary = summarize(status, cases)
        summary["raw_status"] = str(path.relative_to(root))
        summaries.append(summary)
        statuses.append((path, status))
    native_checks = []
    for path, status in statuses:
        if status["spec"]["arm"] != "sglang" or status.get("returncode"):
            continue
        controls = [(other, value) for other, value in statuses
                    if other.parent.parent == path.parent.parent
                    and value["spec"]["arm"] == "loopspec"
                    and bool(value["spec"].get("normalized")) == bool(status["spec"].get("normalized"))
                    and not value.get("returncode")]
        if not controls:
            continue
        control_path, _ = controls[0]
        read_raw = lambda folder: json.loads(next(folder.glob("*/requests.json")).read_text())
        native = read_raw(path.parent)
        control = {(r["prompt_id"], r["round"]): r for r in read_raw(control_path.parent)}
        pairs = []
        for row in native:
            other = control.get((row["prompt_id"], row["round"]))
            if other is not None:
                pairs.append({"prompt_id": row["prompt_id"], "round": row["round"],
                    "input_ids_exact": row["prompt_token_ids"] == other["prompt_token_ids"],
                    "output_first_difference": first_difference(row["output_ids"], other["output_ids"])})
        native_checks.append({"native": str(path.relative_to(root)),
            "loopspec": str(control_path.relative_to(root)), "pairs": pairs,
            "exact": len(pairs) == len(native) and all(p["input_ids_exact"]
                      and p["output_first_difference"] is None for p in pairs)})
    hf_checks = []
    hf_path = root/"ouro_hf_gpu5_retry1/requests.json"
    if hf_path.exists():
        references = {}
        for normalized in (False, True):
            arm = "sglang_normalized" if normalized else "sglang"
            path = root/f"gpu5_ouro/screen/{arm}/status.json"
            status = json.loads(path.read_text())
            # Resolve actual request output mode without assuming its name.
            requests = list(path.parent.glob("*/requests.json"))
            references[normalized] = {r["prompt_id"]: r for r in json.loads(requests[0].read_text())}
        for hf in json.loads(hf_path.read_text()):
            normalized = hf["template_variant"] == "normalized_literal_newlines"
            reference = references[normalized][hf["prompt_id"]]
            hf_checks.append({"name": hf["name"], "template_variant": hf["template_variant"],
                "output_tokens": len(hf["output_ids"]), "finish_reason": hf["finish_reason"],
                "input_ids_exact": hf["prompt_token_ids"] == reference["prompt_token_ids"],
                "output_first_difference": first_difference(hf["output_ids"], reference["output_ids"]),
                "quality": final_quality(hf["text"], cases[hf["prompt_id"]]["expected"])})
    raven_hf_checks = []
    hf_path = root/"raven_hf_gpu5/requests.json"
    native_path = root/"gpu5_deeper_overlay/screen/sglang_fixed_projection"
    if hf_path.exists() and native_path.exists():
        references = {r["prompt_id"]: r for r in json.loads(next(native_path.glob("*/requests.json")).read_text())}
        for hf in json.loads(hf_path.read_text()):
            reference = references[hf["prompt_id"]]
            difference = first_difference(hf["output_ids"], reference["output_ids"])
            raven_hf_checks.append({"name": hf["name"], "policy": hf["policy"],
                "input_ids_exact": hf["prompt_token_ids"] == reference["prompt_token_ids"],
                "output_first_difference": difference,
                "HF_top2_at_first_difference": hf["top2"][difference] if difference is not None and difference < len(hf["top2"]) else None,
                "HF_output_tokens": len(hf["output_ids"]), "native_output_tokens": len(reference["output_ids"]),
                "HF_quality": final_quality(hf["text"], cases[hf["prompt_id"]]["expected"]),
                "native_quality": final_quality(reference["text"], cases[hf["prompt_id"]]["expected"])})
    report = {"root": str(root), "pending": pending, "summaries": summaries, "ouro_hf_checks": hf_checks,
        "raven_hf_checks": raven_hf_checks,
        "native_vs_loopspec_checks": native_checks,
        "scope": "bounded exploratory official-chat sample, not full benchmark accuracy",
        "timing": "sum decode tokens / sum decode seconds; per-suite weighted, not mean of per-request tok/s",
        "strict_parity_reference": "same-GPU LoopSpec, except projection probe uses fresh same-GPU native SGLang",
        "row_proxy": "ordinary recurrent rows plus padded tree rows times K; not FLOPs; excludes block-target core rows"}
    write_json(root/"detailed_report.json", report)
    lines = ["# Official-chat acceleration exploration", "", report["scope"], "",
             "All natural arms use official chat and normal EOS/turn stops, cap 384.", "",
             "| GPU | Phase / configuration | tok/s | Mean cycles | ID parity | Completed |",
             "|---|---|---:|---:|---|---|"]
    for row in summaries:
        rate = f'{row["tok_s"]:.2f}' if row["tok_s"] is not None else "—"
        cycles = f'{row["mean_cycles"]:.2f}' if row["mean_cycles"] is not None else "—"
        parity = "yes" if row["parity_exact"] else "no" if row["parity_exact"] is False else "control / not compared"
        lines.append(f'| {row["gpu"]} | {row["phase"]} / {row["name"]} | {rate} | {cycles} | {parity} | {row["state"]} |')
    lines += ["", "Native SGLang cycle=0 means no LoopSpec cycle metric, not zero forward work.",
              "Ouro fusion has ID differences and is not a strict lossless speed comparison.",
              "Two failed startup configurations are excluded, not measured as slow runs.", "",
              "Full outputs and raw metrics remain under each arm's requests.json/status.json.",
              "Detailed per-prompt quality, row budgets, pending runs, and HF checks: detailed_report.json."]
    (root/"REPORT.md").write_text("\n".join(lines)+"\n")
    print(json.dumps({"summarized": len(summaries), "pending": pending, "ouro_hf_checks": hf_checks}, ensure_ascii=False))


if __name__ == "__main__":
    main()
