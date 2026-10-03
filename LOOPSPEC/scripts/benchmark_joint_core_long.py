"""Longer useful tasks, official chat and normal EOS, cap 1024 by default.

Two arithmetic audits and two mixed tasks require multiple substantive outputs;
there is no minimum output length, repeated filler, or disabled EOS. Capped
requests are retained and explicitly distinguished from natural completions.
Each invocation includes fresh ordinary and K-optimized LoopSpec references.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

from benchmark_chat_exploration import REPO, write_json
from benchmark_joint_core_k_refine import arms as previous_arms
from benchmark_joint_core_k import summarize as previous_summary
from benchmark_q1_tail_sources import main as run_matched


CASES = (
    {
        "name": "inventory_cash_audit", "suite": "arithmetic", "expected": [600],
        "expected_intermediates": {"purchased": 504, "saleable": 444, "sold": 376,
                                  "remaining": 68, "revenue": 1324, "cost": 724},
        "question": (
            "Prepare a worked inventory and cash-flow audit for a school stall. "
            "It buys 12 boxes on Monday and 9 boxes on Tuesday, with 24 pencils in each box. "
            "Each purchased pencil costs $1.25, including pencils that are not sold. "
            "There are 18 damaged pencils and 42 pencils donated for free. "
            "The stall sells 180 pencils at $3 each and another 196 pencils at $4 each. "
            "Packing and transport together cost $94. Unsold pencils bring in no cash during this period. "
            "Show an inventory table from purchases through remaining stock and a separate cash-flow table. "
            "Explain every row, check the inventory independently by summing all destinations of the pencils, "
            "and check the cash profit independently by grouping the two sales revenues and all expenses. "
            "Then explain why using only the cost of sold pencils would answer a different question. "
            "Keep the reasoning clear enough for a student to audit; do not simply list the results. "
            "End with 'Final answer: <cash profit in dollars>' using a single integer."
        ),
    },
    {
        "name": "production_plan_audit", "suite": "arithmetic", "expected": [3360],
        "expected_intermediates": {"a_usable": 1026, "a_profit": 3360,
                                  "b_base_usable": 972, "b_extended_profit": 2745,
                                  "c_usable": 1140, "c_profit": 3350},
        "question": (
            "Compare three production plans for an order of exactly 1000 usable parts, sold at $8 each. "
            "Every raw part costs $3 in materials, including defective and surplus parts. "
            "Labor costs $25 per machine-hour. Surplus usable parts have no revenue for this comparison. "
            "Plan A uses 4 machines, each making 45 raw parts per hour, for 6 hours; exactly 5% of raw parts "
            "are defective and the fixed cost is $800. Plan B uses 3 machines, each making 60 raw parts per "
            "hour, for 6 hours; exactly 10% are defective and the fixed cost is $950. If B cannot fill the "
            "order, it may instead run all 3 machines for 7 total hours, with the same rates and fixed cost. "
            "Plan C uses 2 machines, each making 75 raw parts per hour, for 8 hours; exactly 5% are defective "
            "and the fixed cost is $650. Show the raw production, defects, usable output, surplus or shortfall, "
            "materials, labor, fixed cost and profit for each feasible option, also explaining why any option "
            "is infeasible. Include a comparison table and independent checks for the winning plan. "
            "Discuss why the plan with the most usable parts need not have the highest profit. "
            "Do not round intermediate counts or costs. End with 'Final answer: <highest feasible profit>' "
            "using a single integer."
        ),
    },
    {
        "name": "rolling_average_implementation", "suite": "mixed", "expected": None,
        "question": (
            "Write a small, self-contained Python RollingAverage class for a stream of finite numbers. "
            "The constructor takes a positive integer window size, add(value) updates the window, and "
            "mean() returns None before any values arrive and otherwise the average of the most recent "
            "window-size values. Use O(window size) memory and O(1) work per update, without third-party "
            "libraries. Include runnable tests for empty input, a partially filled window, eviction, "
            "negative values, a size-one window, and invalid window sizes. Explain the state invariant, "
            "walk through the updates 2, 4, 8, 10 for a window of 3, and explain one floating-point limitation. "
            "Present the implementation, tests, and explanation as a complete answer."
        ),
    },
    {
        "name": "pipeline_design_review", "suite": "mixed", "expected": None,
        "question": (
            "Write a concrete design review for a three-stage document-processing pipeline: fetch, parse, "
            "and index. A batch contains 12 documents. Each document takes 4 ms to fetch, 9 ms to parse, "
            "and 3 ms to index. Each stage has one dedicated worker and stages can overlap on different "
            "documents; transfers are free in the initial model. Calculate single-document latency, the "
            "ideal time to finish the batch, and steady-state throughput, showing the reasoning. Then "
            "consider an optimization that halves the number of scheduler cycles but adds an uncovered "
            "8 ms GPU task per document and makes parse and index share the same GPU. Explain which original "
            "assumptions no longer hold, give a defensible lower bound on total work rather than inventing "
            "a precise overlap schedule, and explain why fewer cycles alone cannot prove a speedup. "
            "Finish with a measurement plan covering timestamps, useful versus discarded work, resource "
            "contention, output correctness, and a fair baseline. Use distinct sections and one small table; "
            "provide enough detail to let an engineer reproduce the reasoning."
        ),
    },
)


def arms():
    choices = {spec["name"]: spec for spec in previous_arms()}
    best = choices["joint_k_longest"]
    tile = {**best, "name": "joint_tile_control", "nodes": 12, "mode": "online12",
            "depth": 6, "reserve": 2, "env": {**best["env"],
                "LOOPSPEC_Q1_TREE_CAPTURE_WIDTHS": "1,4,8,12",
                "LOOPSPEC_RAVEN_JOINT_Q1_K_MAX_NORMAL": "12",
                "LOOPSPEC_RAVEN_JOINT_Q1_BASE_BUDGET": "8",
                "LOOPSPEC_RAVEN_JOINT_Q1_TILE_BUDGET": "off"}}
    result = [choices["loopspec"], choices["loopspec_k"], best, tile,
        {**tile, "name": "joint_tile_cap", "env": {**tile["env"],
            "LOOPSPEC_RAVEN_JOINT_Q1_TILE_BUDGET": "cap"}},
        {**tile, "name": "joint_tile_fill", "env": {**tile["env"],
            "LOOPSPEC_RAVEN_JOINT_Q1_TILE_BUDGET": "fill"}},
        choices["joint_k_longest_gate15"],
        {**best, "name": "joint_sibling_audit", "env": {**best["env"],
            "LOOPSPEC_Q1_TREE_SIBLING_AUDIT": "1"}},
    ]
    # Raven stores distinct recurrent-role KV. The prior short-screen 0.55
    # pool exhausts before 1024 outputs; use one matched larger pool for ALL
    # arms, not just the fusion. Preserve the failed v1 artifacts separately.
    return [{**spec, 'mem_fraction_static': 0.70} for spec in result]


def make_manifests(root: Path, *, tokenizer_loader=None, model_root=None, cases=CASES):
    if tokenizer_loader is None:
        from transformers import AutoTokenizer
        tokenizer_loader = AutoTokenizer.from_pretrained
    model_root = REPO / "models" if model_root is None else Path(model_root)
    write_json(root / "cases.json", list(cases))
    for model_name, folder in (("raven", "huginn-0125"), ("ouro", "Ouro-1.4B")):
        model = model_root / folder
        tokenizer = tokenizer_loader(str(model), local_files_only=True, trust_remote_code=True)
        config = json.loads((model / "config.json").read_text())
        generation_file = model / "generation_config.json"
        generation = json.loads(generation_file.read_text()) if generation_file.exists() else config
        eos = generation.get("eos_token_id", config["eos_token_id"])
        eos = [eos] if isinstance(eos, int) else list(eos)
        turn = tokenizer.convert_tokens_to_ids("<|im_end|>") if model_name == "ouro" else None
        stop = sorted(set(eos + ([turn] if turn is not None and turn != tokenizer.unk_token_id else [])))
        rows = []
        for index, case in enumerate(cases):
            messages = [{"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": case["question"]}]
            official = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            rows.append({**case, "prompt_id": index, "messages": messages,
                         "text": official, "input_ids": tokenizer.encode(official, add_special_tokens=False),
                         "eos_token_ids": stop, "model_eos_ids": eos,
                         "template_variant": "official_exact",
                         "official_literal_backslash_n_count": official.count("\\n"),
                         "official_actual_newline_count": official.count("\n")})
        write_json(root / f"{model_name}_prompts.json", rows)


def summarize(status, records, reference, *, cap):
    report = previous_summary(status, records, reference, cap=cap)
    if report['spec']['env'].get('LOOPSPEC_Q1_TREE_SIBLING_AUDIT') == '1':
        report['timing_eligible'] = False
        keys = {key for row in records for key in row['metrics'] if key.startswith('q1_tree_sibling_')}
        report['sibling_opportunities'] = {
            key: (max if '_max_' in key else sum)(row['metrics'].get(key, 0) for row in records)
            for key in sorted(keys)}
        report['notes'].append('Sibling opportunities are diagnostic upper bounds, not reused states or saved cycles; exclude timing.')
    report["notes"].extend([
        "Longer useful tasks are capped, not forced to a minimum length; EOS remains enabled.",
        "Arithmetic final integers are a smoke check, not a full reasoning or benchmark accuracy score.",
        "Capped answers require manual review and must not be described as natural completions.",
    ])
    return report


def main(argv=None, *, arm_builder=arms):
    arguments = list(sys.argv[1:] if argv is None else argv)
    run_matched(["--cap", "1024", "--ids", "0,1,2,3", "--arms", "joint_k_longest", *arguments],
        arm_builder=arm_builder, family="raven_joint_core_long", report_builder=summarize,
        manifest_builder=make_manifests,
        scope="two arithmetic audits and two mixed long-form tasks; official chat, normal EOS, cap explicitly labeled")


if __name__ == "__main__":
    main()
