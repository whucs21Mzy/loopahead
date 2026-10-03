"""Matched Raven tree/ordinary POST merge, official chat and normal EOS.

The default is the existing eight-prompt, 384-token-cap screen. Select
``--suite long_clean`` for the separately labelled 768-cap follow-up: some
of those outputs previously had arithmetic errors or degenerated, so that
suite is not evidence of useful long-answer acceleration without review.
No output length is forced. Every invocation adds fresh same-card original
and K-optimized LoopSpec controls, archives source, and checks every output
ID by (round, prompt_id). Bulk materialization is isolated after POST fusion.
The POST check arms are diagnostic, never timing.
"""
from __future__ import annotations

import argparse
import math
import sys

from benchmark_joint_core_k import summarize as previous_summary
from benchmark_joint_core_k_refine import arms as previous_arms
from benchmark_joint_core_long_clean import make_manifests as long_clean_manifests
from benchmark_q1_tail_sources import main as run_matched


PREFIX = "joint_post_"
BULK_PREFIX = "q1_materialize_"
REQUIRED_CHECK_ERRORS = ("joint_post_logits_max_error", "joint_post_kv_max_error")


def maximum_error(values):
    # Python's max can conceal a later NaN (max(0, nan) == 0). A failed
    # diagnostic must remain visible independent of request ordering.
    values = list(values)
    return next((value for value in values if not math.isfinite(value)), max(values))


def arms():
    choices = {spec["name"]: spec for spec in previous_arms()}
    best = choices["joint_k_longest"]
    # Equal capture arenas isolate replay/merging from graph allocation. Keep
    # the previous fixed 8-node budget; this is not another tile-budget test.
    common = {**best["env"],
              "LOOPSPEC_RAVEN_Q1_BULK_MATERIALIZE": "0",
              "LOOPSPEC_RAVEN_JOINT_Q1_POST_CAPTURE": "1",
              "LOOPSPEC_RAVEN_JOINT_Q1_POST_CHECK": "0",
              "LOOPSPEC_RAVEN_JOINT_Q1_TILE_BUDGET": "off",
              "LOOPSPEC_RAVEN_JOINT_Q1_BASE_BUDGET": "0"}
    variants = [
        {**best, "name": "joint_post_off", "env": {
            **common, "LOOPSPEC_RAVEN_JOINT_Q1_POST": "0"}},
        {**best, "name": "joint_post_on", "env": {
            **common, "LOOPSPEC_RAVEN_JOINT_Q1_POST": "1"}},
        {**best, "name": "joint_post_bulk", "env": {
            **common, "LOOPSPEC_RAVEN_JOINT_Q1_POST": "1",
            "LOOPSPEC_RAVEN_Q1_BULK_MATERIALIZE": "1"}},
        {**best, "name": "joint_post_check", "env": {
            **common, "LOOPSPEC_RAVEN_JOINT_Q1_POST": "1",
            "LOOPSPEC_RAVEN_JOINT_Q1_POST_CHECK": "1"}},
        {**best, "name": "joint_post_bulk_check", "env": {
            **common, "LOOPSPEC_RAVEN_JOINT_Q1_POST": "1",
            "LOOPSPEC_RAVEN_JOINT_Q1_POST_CHECK": "1",
            "LOOPSPEC_RAVEN_Q1_BULK_MATERIALIZE": "1"}},
    ]
    return [{**spec, "mem_fraction_static": 0.70, "env": {
        "LOOPSPEC_RAVEN_Q1_BULK_MATERIALIZE": "0", **spec["env"]}}
            for spec in (choices["loopspec"], choices["loopspec_k"], *variants)]


def summarize(status, records, reference, *, cap):
    report = previous_summary(status, records, reference, cap=cap)
    keys = {key for row in records for key in row["metrics"] if key.startswith(PREFIX)}
    post = {
        key: (maximum_error if key.endswith("_error") else sum)(
            row["metrics"].get(key, 0) for row in records)
        for key in sorted(keys)
    }
    report["joint_post"] = post
    bulk_keys = {key for row in records for key in row["metrics"] if key.startswith(BULK_PREFIX)}
    bulk = {key: sum(row["metrics"].get(key, 0) for row in records)
            for key in sorted(bulk_keys)}
    report["q1_materialize"] = bulk
    report["joint_post_requests"] = [
        {"round": row["round"], "prompt_id": row["prompt_id"],
         "metrics": {key: value for key, value in row["metrics"].items()
                     if key.startswith((PREFIX, BULK_PREFIX))}}
        for row in records
    ]
    env = report["spec"]["env"]
    enabled = env.get("LOOPSPEC_RAVEN_JOINT_Q1_POST") == "1"
    check = env.get("LOOPSPEC_RAVEN_JOINT_Q1_POST_CHECK") == "1"
    if env.get("LOOPSPEC_RAVEN_Q1_BULK_MATERIALIZE") == "1" and (
            bulk.get("q1_materialize_role_calls", 0) <= 0
            or bulk.get("q1_materialize_state_calls", 0) <= 0):
        report["eligible"] = report["timing_eligible"] = False
        report["notes"].append("Requested bulk materialization did not execute both role and state paths.")
    report["joint_post_check_exact"] = None
    if enabled and post.get("joint_post_calls", 0) <= 0:
        report["eligible"] = report["timing_eligible"] = False
        report["notes"].append("Requested POST merge never executed; not a valid merge experiment.")
    if check:
        checked_rows = [row["metrics"] for row in records
                        if row["metrics"].get("joint_post_checks", 0) > 0]
        errors_present = checked_rows and all(
            key in metrics for metrics in checked_rows for key in REQUIRED_CHECK_ERRORS)
        errors = [value for key, value in post.items() if key.endswith("_error")]
        exact = (post.get("joint_post_checks", 0) > 0 and errors_present
                 and all(math.isfinite(value) and value == 0 for value in errors))
        report["joint_post_check_exact"] = exact
        report["timing_eligible"] = False
        if not exact:
            report["eligible"] = False
            report["notes"].append("POST diagnostic must run and report exact finite logits/KV equality.")
        report["notes"].append("POST_CHECK replays comparisons and reads diagnostic errors; exclude all its timing from speedup claims.")
    report["notes"].extend([
        "POST on/off use identical captured arenas, fixed 8-node/depth-6 tree, gate 2, longest suffix and shared K core.",
        "POST fusion reduces graph/model batch launches, not the number of recurrent iterations or final verification requirements.",
        "The bulk arm adds only accepted-path hidden/KV materialization to POST on; compare it with POST on, not POST off, to isolate that saving.",
        "Throughput is summed decode tokens divided by summed decode seconds; inspect normal EOS, output content and cycles separately.",
    ])
    return report


def summarize_long_clean(status, records, reference, *, cap):
    report = summarize(status, records, reference, cap=cap)
    report["notes"].append(
        "Long-clean is a quality-screen suite, not established useful long text: prior arithmetic errors and mixed repetition require content review; capped outputs are not natural completions.")
    return report


def main(argv=None, *, arm_builder=arms):
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--suite", choices=("normal", "long_clean"), default="normal")
    suite, remaining = parser.parse_known_args(arguments)
    long_clean = suite.suite == "long_clean"
    defaults = ["--cap", "768" if long_clean else "384",
                "--ids", "0,1,2,3" if long_clean else "0,1,2,3,4,5,6,7",
                "--arms", "joint_post_off,joint_post_on,joint_post_bulk"]
    run_matched([*defaults, *remaining], arm_builder=arm_builder,
        family="raven_joint_post_" + suite.suite,
        report_builder=summarize_long_clean if long_clean else summarize,
        manifest_builder=long_clean_manifests if long_clean else None,
        scope=("matched tree/ordinary POST merge; official chat and normal EOS; "
               + ("long-clean quality screen, prior content failures retained" if long_clean
                  else "existing eight-prompt normal-EOS screen")))


if __name__ == "__main__":
    main()
