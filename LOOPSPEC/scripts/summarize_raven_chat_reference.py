"""Compare genuine argmax HF reference against unchanged serving records."""
import argparse
import json
from pathlib import Path

from raven_chat_quality import answer_quality
from run_raven_parity_short import first_difference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--serving", type=Path, required=True)
    args = parser.parse_args()
    hf = json.loads((args.reference / "requests.json").read_text())
    native = json.loads((args.serving / "sglang/native_sglang/requests.json").read_text())
    cases = json.loads((args.serving / "prompts.json").read_text())
    by_case = {r["prompt_id"]: r for r in native if r["round"] == 0}
    rows = []
    for row in hf:
        baseline = by_case[row["prompt_id"]]
        diff = first_difference(baseline["output_ids"], row["output_ids"])
        detail = None
        if diff is not None and diff < min(len(baseline["output_ids"]), len(row["output_ids"])):
            detail = {"zero_based_step": diff, "serving_id": baseline["output_ids"][diff],
                      "HF_id": row["output_ids"][diff], "HF_top2": row["top2"][diff]}
        rows.append({"policy": row["policy"], "name": row["name"],
                     "prompt_ids_exact": row["prompt_token_ids"] == baseline["prompt_token_ids"],
                     "first_difference": diff, "first_difference_detail": detail,
                     "HF_finish_reason": row["finish_reason"],
                     "serving_finish_reason": baseline["finish_reason"],
                     "HF_text": row["text"], "serving_text": baseline["text"],
                     "HF_quality": answer_quality(row["text"], cases[row["prompt_id"]]["expected"]),
                     "serving_quality": answer_quality(baseline["text"], cases[row["prompt_id"]]["expected"])})
    report = {"reference": str(args.reference.resolve()), "serving": str(args.serving.resolve()),
              "reference_rule": "argmax (not topk first)", "not_full_benchmark_accuracy": True,
              "all_ids_exact": all(r["prompt_ids_exact"] and r["first_difference"] is None for r in rows),
              "rows": rows}
    (args.reference/"serving_comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps([{k:v for k,v in r.items() if not k.endswith("_text")} for r in rows], indent=2))


if __name__ == "__main__":
    main()
