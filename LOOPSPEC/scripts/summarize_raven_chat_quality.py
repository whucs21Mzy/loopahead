"""Re-score retained raw chat outputs without changing outputs or timings."""
import argparse
import json
from pathlib import Path

from raven_chat_quality import answer_quality


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads((args.root/"prompts.json").read_text())
    manifest = json.loads((args.root/"comparison.json").read_text())
    report = {"source":str(args.root.resolve()), "scorer":"conservative final marker, explicit units v2",
              "not_full_benchmark_accuracy":True, "groups":[]}
    for group in manifest["groups"]:
        arm = group["arm"]
        if group["returncode"]:
            continue
        mode = "online16" if arm.startswith("fusion") else {"sglang":"native_sglang", "loopspec":"native"}.get(arm)
        rows = json.loads((args.root/arm/(mode or "")/"requests.json").read_text())
        audited = []
        for row in rows:
            case = cases[row["prompt_id"]]
            metric = row.get("metrics", {})
            reason = row["finish_reason"]
            eos = reason == "eos" if isinstance(reason,str) else reason.get("type") == "stop"
            audited.append({"name":case["name"],"policy":row.get("policy"),"round":row.get("round"),
                            "text":row["text"],"output_tokens":len(row["output_ids"]),
                            "eos_terminated":eos,"quality":answer_quality(row["text"],case["expected"]),
                            "tok_s":metric.get("decode_tok_s"),"decode_seconds":metric.get("decode_seconds"),
                            "decode_tokens":metric.get("decode_tokens"),"cycles":metric.get("pipeline_cycles"),
                            "tree_calls":metric.get("q1_tree_calls",0),"tree_accepted":metric.get("q1_tree_accepted",0),
                            "tree_warmup_skips":metric.get("q1_tree_skipped_warmup",0),
                            "topk_staged":metric.get("q1_tree_topk_staged",0),
                            "topk_promoted":metric.get("q1_tree_topk_promoted",0)})
        by_case = []
        for case in cases:
            subset=[r for r in audited if r["name"] == case["name"]]
            seconds=sum(r["decode_seconds"] or 0 for r in subset)
            by_case.append({"name":case["name"],"tok_s":sum(r["decode_tokens"] or 0 for r in subset)/seconds if seconds else None,
                            "mean_cycles":sum(r["cycles"] or 0 for r in subset)/len(subset) if arm!="hf" and arm!="sglang" else None,
                            "statuses":[r["quality"]["answer_status"] for r in subset],
                            "eos_all":all(r["eos_terminated"] for r in subset),
                            "output_lengths":[r["output_tokens"] for r in subset]})
        report["groups"].append({"arm":arm,"requests":audited,"cases":by_case})
    (args.root/"quality_audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps([{k:g[k] for k in ("arm","cases")} for g in report["groups"]],ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
