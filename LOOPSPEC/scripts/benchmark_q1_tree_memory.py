"""Run matched long-generation q1-tree memory ablations on one GPU.

Each request starts a fresh automaton. Comparing cumulative 64/256/512-token
runs of the same prompt reveals whether online learning helps *within* a
request; repeated requests measure run-to-run variability, not persistence.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import re
import signal
import statistics
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


PROMPTS = (
    "Solve carefully and show your reasoning: A shop has 17 boxes with 23 pencils each. "
    "It gives away 48 pencils, then packs the rest equally into 7 bags. "
    "How many pencils are in each full bag, and how many remain?\n",
    "Continue this technical note with concrete examples and explanations. "
    "A looped transformer repeatedly refines one token representation. "
    "Speculative decoding can overlap early and late iterations, but verification must preserve the target output.\n",
    "Continue the following repetitive pattern and explain the rule: "
    "alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta\n",
)
ARITHMETIC_PROMPTS = ("Solve: 17 * 23 =",)
STABILITY_PROMPTS = (ARITHMETIC_PROMPTS[0], PROMPTS[0])
CONTROLLED_PROMPTS = (
    "Solve: 17 * 23 =",
    "Solve: 19 * 17 =",
    "Solve: 42 + 58 =",
)


def http_json(url: str, payload: dict | None = None, timeout: float = 5) -> dict:
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=body,
        headers={"Content-Type": "application/json"} if body else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def ready(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            return response.status == 200
    except (OSError, TimeoutError, http.client.HTTPException):
        return False


def metrics_from_log(path: Path, count: int, *, request_ids=None,
                     timeout: float = 10, poll: float = 0.05) -> list[dict]:
    """Match completed requests by identity, tolerating delayed log publication.

    A response can arrive before its final diagnostic log is serialized. A
    warmup row can make the row count look sufficient even while that log is
    missing. The legacy count-only form is retained for POST-EXIT audits, not
    for attaching live benchmark metrics.
    """
    if count < 0 or timeout < 0 or poll <= 0:
        raise ValueError("nonnegative count/timeout and positive poll required")
    expected = list(request_ids) if request_ids is not None else None
    if expected is not None and (len(expected) != count or len(set(expected)) != count
            or any(not isinstance(rid, str) or not rid for rid in expected)):
        raise ValueError("request IDs must be nonempty, unique and match the record count")
    if count == 0:
        return []
    deadline = time.monotonic() + timeout
    while True:
        rows = []
        content = path.read_text(errors="replace") if path.exists() else ""
        for line in content.splitlines(keepends=True):
            match = re.search(r"generation_metrics (\{[^\n]*\})", line)
            if match is None:
                continue
            try:
                rows.append(json.loads(match.group(1)))
            except json.JSONDecodeError:
                if line.endswith("\n"):
                    raise  # A malformed complete row is not a publication race.
                continue
        if expected is None:
            if len(rows) < count:
                raise RuntimeError(f"only {len(rows)} metrics rows for {count} requests: {path}")
            return rows[-count:]
        by_id = {}
        wanted = set(expected)
        for row in rows:
            rid = row.get("request_id")
            if rid not in wanted:
                continue
            if rid in by_id:
                raise RuntimeError(f"duplicate generation metrics for request {rid}: {path}")
            by_id[rid] = row
        missing = [rid for rid in expected if rid not in by_id]
        if not missing:
            return [by_id[rid] for rid in expected]
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(f"missing generation metrics for request IDs {missing}: {path}")
        time.sleep(min(poll, remaining))


def attach_metrics(records, rows):
    """Reject shifted or cross-request accounting before publishing a result."""
    for record, metrics in zip(records, rows, strict=True):
        if record.get("request_id") != metrics.get("request_id") or not record.get("request_id"):
            raise RuntimeError("generation metrics request identity does not match the response")
        completion = record.get("completion_tokens")
        output_ids = record.get("output_ids")
        if completion is None or (output_ids is not None and len(output_ids) != completion):
            raise RuntimeError("completion token count does not match returned output IDs")
        if metrics.get("decode_tokens") != max(0, completion - 1):
            raise RuntimeError("decode token count does not match this request's completion")
        record["metrics"] = metrics


def first_output_id_mismatch(reference: list[int], candidate: list[int]) -> int | None:
    """Return the zero-based first differing token, including unequal lengths."""
    for index, (expected, actual) in enumerate(zip(reference, candidate)):
        if expected != actual:
            return index
    return min(len(reference), len(candidate)) if len(reference) != len(candidate) else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=6)
    parser.add_argument("--port", type=int, default=32361)
    parser.add_argument(
        "--model", type=str, default="models/Ouro-1.4B",
        help="local model path or Hugging Face model ID",
    )
    parser.add_argument(
        "--server-timeout", type=int, default=1800,
        help="server process timeout in seconds (increase for large full-dataset runs)",
    )
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--request-timeout", type=float, default=180,
                        help="HTTP timeout per generation request, in seconds")
    parser.add_argument("--mem-fraction-static", type=float,
                        help="Forward the KV/model static memory fraction to SGLang")
    parser.add_argument("--context-length", type=int,
                        help="Bound serving KV/attention capacity for ALL modes; model RoPE is unchanged")
    parser.add_argument("--prefill-buffer-tokens", type=int,
                        help="Set SGLang chunked-prefill/eager input capacity for full-prompt recurrent prefill")
    parser.add_argument("--lengths", type=int, nargs="+", default=[64, 256, 512])
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--sampling-seed', type=int, default=1234)
    parser.add_argument("--modes", nargs="+", default=["native", "static2", "online2"])
    parser.add_argument(
        "--first", type=int, default=1,
        help="LoopSpec first proposal depth (Raven checkpoints commonly use 2)",
    )
    parser.add_argument(
        "--second", type=int, default=2,
        help="LoopSpec second proposal depth (Raven recurrence-32 commonly uses 8)",
    )
    parser.add_argument("--tree-depth", type=int, default=3)
    parser.add_argument('--tree-nodes', type=int,
                        help='Explicit 1..64 budget for plain online trees; otherwise mode supplies the budget')
    parser.add_argument(
        "--raven-parallel-tree", action="store_true",
        help="use the experimental batched per-role Raven q1 verifier",
    )
    parser.add_argument(
        "--tree-warmup-tokens", type=int, default=0,
        help="use ordinary q1 for tree roots below this completion position (not committed-token count)",
    )
    parser.add_argument("--breadth", type=int, default=4)
    parser.add_argument("--committed-logits-only", action="store_true",
                        help="disable branch-local logits overlay independently of target-block mode")
    parser.add_argument("--min-history-support", type=int, default=1)
    parser.add_argument("--min-mean-accepted", type=float,
                        help="override the q1-tree root-token yield gate")
    parser.add_argument("--block-min-tokens", type=int,
                        help="override the minimum block path length for commit modes")
    parser.add_argument("--history-span", type=int, default=0,
                        help="verified automaton pattern length; 0 keeps the n-gram length")
    parser.add_argument("--history-chain", action="store_true",
                        help="retrieve frequent historical chains instead of branching history")
    parser.add_argument("--history-only", action="store_true",
                        help="disable committed q1-logit refill; test verified trie paths alone")
    parser.add_argument(
        "--block-bonus-prefetch", action="store_true",
        help="prefetch the q1 stage of a block's bonus token and promote it on final match",
    )
    parser.add_argument(
        "--block-bonus-q2-overlap", action="store_true",
        help="also run q2 for the bonus lane while block final verification is in flight",
    )
    parser.add_argument(
        "--block-bonus-wavefront", action="store_true",
        help="also precompute q1 for the bonus successor before block selection",
    )
    parser.add_argument(
        "--block-bonus-tree-cache", action="store_true",
        help="cache two post-block q1 nodes in the ECHO tree instead of replaying them",
    )
    parser.add_argument(
        "--decode-graph-max-bs", type=int,
        help="Optionally cap SGLang decode graph capture sizes for matched GPU runs.",
    )
    parser.add_argument(
        "--prompt-set",
        choices=("mixed", "arithmetic", "stability", "controlled", "repetitive", "gsm8k20", "gsm8k_full"),
        default="mixed",
    )
    parser.add_argument(
        "--prompt-limit", type=int,
        help="run only the first N prompts from the selected prompt set",
    )
    parser.add_argument(
        "--prompt-ids", type=int, nargs="+",
        help="run only these zero-based prompt indices from the selected set",
    )
    parser.add_argument("--gsm8k-arrow", type=Path,
                        help="cached gsm8k-test.arrow file for the GSM8K prompt sets")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-manifest", type=Path,
                        help="JSON list with rendered text and exact input_ids; avoids double BOS")
    parser.add_argument("--respect-eos", action="store_true",
                        help="normal generation: stop at EOS instead of forcing the output length")
    parser.add_argument("--eos-token-ids", type=int, nargs="+",
                        help="explicit model stop IDs (used only with --respect-eos)")
    parser.add_argument(
        "--save-output-ids", action="store_true",
        help="include raw generated token IDs in requests.json for exact-equivalence debugging",
    )
    parser.add_argument(
        "--native-q1-only", action="store_true",
        help="diagnostic: run the plain 'native' LoopSpec arm without a q2 readout",
    )
    parser.add_argument('--q1-only', action='store_true',
                        help='disable q2 in native or ordinary q1-tree modes (no block/private paths)')
    parser.add_argument(
        "--deterministic-inference", action="store_true",
        help="pass SGLang's batch-invariant deterministic inference flag",
    )
    parser.add_argument(
        "--fp32-lm-head", action="store_true",
        help="compute the final vocabulary projection in FP32 for a numeric-parity ablation",
    )
    parser.add_argument(
        "--model-dtype", choices=("float16", "bfloat16", "float32"),
        help="override the server model dtype for a numeric-parity ablation",
    )
    parser.add_argument(
        "--model-total-ut-steps", type=int,
        help="override Ouro loop count for structural testing without retraining",
    )
    parser.add_argument(
        "--triton-kv-splits", type=int,
        help="override Triton decode KV split count for a numeric-parity ablation",
    )
    parser.add_argument(
        "--singleton-verify-attention", action="store_true",
        help="use one-token TARGET_VERIFY attention in ordinary LoopSpec recurrent graphs",
    )
    parser.add_argument(
        "--tree-decode-attention", action="store_true",
        help="use per-node ordinary DECODE attention for q1 tree/block graphs",
    )
    parser.add_argument(
        "--disable-decode-cuda-graph", action="store_true",
        help="disable decode CUDA graphs for an eager parity diagnostic",
    )
    parser.add_argument(
        "--teacher-force-source", type=Path,
        help="requests.json whose prompt IDs and generated IDs form a fixed prefix",
    )
    parser.add_argument("--teacher-force-prompt-id", type=int, default=0)
    parser.add_argument("--teacher-force-round", type=int, default=0)
    parser.add_argument(
        "--teacher-force-prefix-tokens", type=int,
        help="number of reference completion IDs to append to the saved prompt IDs",
    )
    args = parser.parse_args()
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error('temperature must be finite and nonnegative')
    if args.eos_token_ids and (not args.respect_eos or any(x < 0 for x in args.eos_token_ids)):
        parser.error("--eos-token-ids requires --respect-eos and nonnegative IDs")
    manifest_rows = None
    if args.prompt_manifest:
        if args.teacher_force_source or args.gsm8k_arrow:
            parser.error("prompt manifest cannot be combined with replay/GSM8K sources")
        manifest_rows = json.loads(args.prompt_manifest.read_text())
        if (not isinstance(manifest_rows, list) or not manifest_rows
                or any(not isinstance(r.get("text"), str) or not r.get("input_ids")
                       or any(not isinstance(x, int) or x < 0 for x in r["input_ids"])
                       for r in manifest_rows)):
            parser.error("manifest must contain rendered text and nonempty valid input_ids")
    if args.block_bonus_q2_overlap and not args.block_bonus_prefetch:
        parser.error("--block-bonus-q2-overlap requires --block-bonus-prefetch")
    if (
        args.block_bonus_wavefront
        and not args.block_bonus_q2_overlap
        and not args.block_bonus_tree_cache
    ):
        parser.error(
            "--block-bonus-wavefront requires q2 overlap, or the Raven tree-cache path"
        )
    if args.block_bonus_tree_cache and not args.block_bonus_wavefront:
        parser.error("--block-bonus-tree-cache requires --block-bonus-wavefront")
    if (
        args.block_bonus_tree_cache
        and not args.block_bonus_q2_overlap
        and not args.raven_parallel_tree
    ):
        parser.error(
            "tree-cached bonus wavefront without q2 overlap requires --raven-parallel-tree"
        )
    plain_tree_modes = {'online4', 'online8', 'online12', 'online16', 'online32'}
    if args.tree_nodes is not None and (
            not 1 <= args.tree_nodes <= 64 or not set(args.modes) <= plain_tree_modes):
        parser.error('--tree-nodes needs a 1..64 budget and a plain online tree mode')
    valid_modes = {
        "native", "native_sglang", "static2", "static32", "history2", "online2", "online2q2",
        "online16commitngram", "online16commitlogits",
        "online16commitlogitsfinal",
        "online16commitdelay1", "online16commitdelay2",
        "online16commitdelay4", "online16commitdelay8",
        "online16commitdelay16", "online16commitdelay32",
        "online4", "online8", "online12", "online16", "online32", "online32early",
        "online32block", "online32commit", "online32nogate",
        "online32commitnogate", "online8commit", "online16block", "online16commit",
        "online32adaptive", "online32adaptivecommit",
        "online32adaptiveblock",
        "online16adaptive",
        "online32commitgate3",
        "online32commitgate3min4",
        "online32commitgate4",
        "online32commitgate5",
        "online32commitgate4min6",
        "online16commitgate4",
        "online16commitgate4min4",
        "online32gate4",
        "online32gate4target",
        "online32commitgate4target",
    }
    if (not set(args.modes) <= valid_modes or args.rounds < 1 or args.tree_depth < 1
            or args.tree_warmup_tokens < 0):
        parser.error(f"modes must be in {sorted(valid_modes)} and rounds/tree-depth positive")
    if args.native_q1_only and not set(args.modes) <= {"native", "native_sglang"}:
        parser.error("--native-q1-only only supports native and native_sglang modes")
    if args.q1_only and not set(args.modes) <= {'native', 'native_sglang', 'online8', 'online12', 'online16', 'online32'}:
        parser.error('--q1-only supports native or ordinary q1-tree modes without blocks')
    disable_q2 = args.native_q1_only or args.q1_only
    replay_prefix = None
    if args.teacher_force_source is not None:
        if args.teacher_force_prefix_tokens is None or args.teacher_force_prefix_tokens < 0:
            parser.error("teacher-forced replay requires nonnegative --teacher-force-prefix-tokens")
        if args.lengths != [1] or args.rounds != 1:
            parser.error("teacher-forced replay requires --lengths 1 --rounds 1")
        source_rows = json.loads(args.teacher_force_source.read_text())
        source_row = next(
            (
                row for row in source_rows
                if row["prompt_id"] == args.teacher_force_prompt_id
                and row["round"] == args.teacher_force_round
            ),
            None,
        )
        if source_row is None or source_row.get("prompt_token_ids") is None:
            parser.error("source row is missing or has no saved prompt_token_ids")
        if args.teacher_force_prefix_tokens > len(source_row["output_ids"]):
            parser.error("teacher-forced prefix exceeds saved completion length")
        replay_prefix = (
            source_row["prompt_token_ids"]
            + source_row["output_ids"][:args.teacher_force_prefix_tokens]
        )
        prompts = ("<teacher-forced-token-prefix>",)
    elif any(value is not None for value in (
        args.teacher_force_prefix_tokens,
    )):
        parser.error("--teacher-force-prefix-tokens requires --teacher-force-source")
    if (any(length < 1 for length in args.lengths)
            or (args.model_total_ut_steps is not None and args.model_total_ut_steps < 4)
            or (args.triton_kv_splits is not None and args.triton_kv_splits < 1)
            or args.breadth < 1 or args.min_history_support < 1
            or (args.block_min_tokens is not None and not 2 <= args.block_min_tokens <= args.tree_depth)
            or args.history_span < 0 or (args.history_span and args.history_span < 4)
            or args.server_timeout < 1 or args.request_timeout <= 0
            or (args.mem_fraction_static is not None and not 0 < args.mem_fraction_static < 1)
            or (args.context_length is not None and args.context_length < 1)
            or (args.min_mean_accepted is not None and args.min_mean_accepted < 1)):
        parser.error("lengths, breadth, and history support must be positive")
    if manifest_rows is not None:
        prompts = tuple(row["text"] for row in manifest_rows)
    elif args.prompt_set in ("gsm8k20", "gsm8k_full"):
        if args.gsm8k_arrow is None or not args.gsm8k_arrow.is_file():
            parser.error(f"{args.prompt_set} requires an existing --gsm8k-arrow")
        from datasets import Dataset
        dataset = Dataset.from_file(str(args.gsm8k_arrow))
        if args.prompt_set == "gsm8k_full" and len(dataset) != 1319:
            parser.error(f"gsm8k_full requires the complete 1,319-example test split, got {len(dataset)}")
        prompt_count = min(20, len(dataset)) if args.prompt_set == "gsm8k20" else len(dataset)
        prompts = tuple(
            f"Question: {dataset[index]['question']}\nLet's think step by step.\n"
            for index in range(prompt_count)
        )
    else:
        prompts = (
            ARITHMETIC_PROMPTS if args.prompt_set == "arithmetic"
            else STABILITY_PROMPTS if args.prompt_set == "stability"
            else CONTROLLED_PROMPTS if args.prompt_set == "controlled"
            else PROMPTS[2:3] if args.prompt_set == "repetitive"
            else PROMPTS
        )
    if replay_prefix is not None:
        prompts = ("<teacher-forced-token-prefix>",)
    if args.prompt_ids is not None:
        if (args.prompt_limit is not None or replay_prefix is not None
                or len(set(args.prompt_ids)) != len(args.prompt_ids)
                or any(not 0 <= index < len(prompts) for index in args.prompt_ids)):
            parser.error("--prompt-ids needs distinct in-range indices, without prompt limit/replay")
        prompt_items = tuple((index, prompts[index]) for index in args.prompt_ids)
    else:
        prompt_items = tuple(enumerate(prompts))
    if args.prompt_limit is not None:
        if replay_prefix is not None or not 1 <= args.prompt_limit <= len(prompts):
            parser.error("--prompt-limit must select 1..N prompts without teacher forcing")
        prompt_items = prompt_items[:args.prompt_limit]

    repo = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "run_config.json").write_text(json.dumps({
        "gpu": args.gpu,
        "port": args.port,
        "model": args.model,
        "server_timeout_seconds": args.server_timeout,
        "request_timeout_seconds": args.request_timeout,
        "mem_fraction_static": args.mem_fraction_static,
        "context_length": args.context_length,
        "rounds": args.rounds,
        "lengths": args.lengths,
        "modes": args.modes,
        "loopspec_first": args.first,
        "loopspec_second": None if disable_q2 else args.second,
        "tree_depth": args.tree_depth,
        "raven_parallel_tree": args.raven_parallel_tree,
        "raven_reuse_wavefront": os.environ.get(
            "LOOPSPEC_RAVEN_REUSE_WAVEFRONT", "1"
        ) == "1",
        "raven_reuse_subtree": os.environ.get(
            "LOOPSPEC_RAVEN_REUSE_SUBTREE", "1"
        ) == "1",
        "raven_fuse_root_final": os.environ.get(
            "LOOPSPEC_RAVEN_Q1_FUSE_ROOT_FINAL"
        ) == "1",
        "raven_block_tail_overlap": os.environ.get(
            "LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_OVERLAP"
        ) == "1",
        "raven_block_dense_state": os.environ.get(
            "LOOPSPEC_RAVEN_BLOCK_DENSE_STATE", "0"
        ) == "1",
        "raven_block_bulk_kv": os.environ.get("LOOPSPEC_RAVEN_BLOCK_BULK_KV", "0") == "1",
        "raven_block_late_takeover": os.environ.get(
            "LOOPSPEC_RAVEN_Q1_BLOCK_LATE_TAKEOVER", "0"
        ) == "1",
        "raven_block_max_tokens": int(os.environ.get("LOOPSPEC_RAVEN_BLOCK_MAX_TOKENS", "0")),
        "raven_refill_catchup_cycles": int(os.environ.get(
            "LOOPSPEC_RAVEN_REFILL_CATCHUP_CYCLES", "0"
        )),
        "raven_private_staircase_cycles": int(os.environ.get(
            "LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_CYCLES", "0"
        )),
        "raven_private_staircase_max_lanes": int(os.environ.get(
            "LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_MAX_LANES", "32"
        )),
        "raven_private_staircase_fill_q1": os.environ.get(
            "LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_FILL_Q1", "0"
        ) == "1",
        "raven_private_staircase_decode": os.environ.get(
            "LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_DECODE", "0"
        ) == "1",
        "raven_private_staircase_no_copy": os.environ.get(
            "LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_NO_COPY", "0"
        ) == "1",
        "raven_private_staircase_lifecycle": os.environ.get(
            "LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_LIFECYCLE", "0"
        ) == "1",
        "raven_private_staircase_compact_readback": os.environ.get(
            "LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_COMPACT_READBACK", "0"
        ) == "1",
        "raven_private_decode_graphs": os.environ.get("LOOPSPEC_RAVEN_PRIVATE_DECODE_GRAPHS", "0") == "1",
        "raven_private_async_k": os.environ.get("LOOPSPEC_RAVEN_PRIVATE_ASYNC_K", "0") == "1",
        "raven_private_async_q2": os.environ.get("LOOPSPEC_RAVEN_PRIVATE_ASYNC_Q2", "0") == "1",
        "raven_private_fused_k": os.environ.get("LOOPSPEC_RAVEN_PRIVATE_FUSED_K", "0") == "1",
        "raven_block_core_group": os.environ.get("LOOPSPEC_RAVEN_BLOCK_CORE_GROUP", "0") == "1",
        "raven_private_block_window": os.environ.get("LOOPSPEC_RAVEN_PRIVATE_BLOCK_WINDOW", "0") == "1",
        "raven_private_block_window_extra_k": os.environ.get("LOOPSPEC_RAVEN_PRIVATE_BLOCK_WINDOW_EXTRA_K", "0") == "1",
        "raven_private_role_window": os.environ.get("LOOPSPEC_RAVEN_PRIVATE_ROLE_WINDOW", "0") == "1",
        "raven_private_rolling_targets": os.environ.get("LOOPSPEC_RAVEN_PRIVATE_ROLLING_TARGETS", "0") == "1",
        "raven_private_critical_policy": os.environ.get("LOOPSPEC_RAVEN_PRIVATE_CRITICAL_POLICY", "all"),
        "raven_private_critical_tail_guard": int(os.environ.get("LOOPSPEC_RAVEN_PRIVATE_CRITICAL_TAIL_GUARD", "0")),
        "raven_private_critical_keep_gap": os.environ.get("LOOPSPEC_RAVEN_PRIVATE_CRITICAL_KEEP_GAP", "0") == "1",
        "raven_private_critical_headroom": int(os.environ.get("LOOPSPEC_RAVEN_PRIVATE_CRITICAL_HEADROOM", "0")),
        "raven_continuous_window_policy": os.environ.get("LOOPSPEC_RAVEN_CONTINUOUS_WINDOW", "off"),
        "raven_continuous_window_max_tokens": int(os.environ.get("LOOPSPEC_RAVEN_CONTINUOUS_WINDOW_MAX_TOKENS", "8")),
        "raven_continuous_window_capture_tokens": int(os.environ.get("LOOPSPEC_RAVEN_CONTINUOUS_WINDOW_CAPTURE_TOKENS", "0")),
        "raven_continuous_window_head_goal": os.environ.get("LOOPSPEC_RAVEN_CONTINUOUS_WINDOW_HEAD_GOAL", "0") == "1",
        "raven_continuous_window_chain_goal": os.environ.get("LOOPSPEC_RAVEN_CONTINUOUS_WINDOW_CHAIN_GOAL", "0") == "1",
        "raven_ordinary_final_reuse_audit": os.environ.get("LOOPSPEC_RAVEN_ORDINARY_FINAL_REUSE_AUDIT", "0") == "1",
        "raven_ordinary_two_cycle": os.environ.get("LOOPSPEC_RAVEN_ORDINARY_TWO_CYCLE", "0") == "1",
        "raven_ordinary_core_k": os.environ.get("LOOPSPEC_RAVEN_ORDINARY_CORE_K", "0") == "1",
        "raven_ordinary_k_carry": os.environ.get("LOOPSPEC_RAVEN_ORDINARY_K_CARRY", "0") == "1",
        "raven_private_q2_late_read": os.environ.get("LOOPSPEC_RAVEN_PRIVATE_Q2_LATE_READ", "0") == "1",
        "raven_private_async_timing": os.environ.get("LOOPSPEC_RAVEN_PRIVATE_ASYNC_TIMING", "0") == "1",
        "raven_private_async_split": os.environ.get("LOOPSPEC_RAVEN_PRIVATE_ASYNC_SPLIT", "0") == "1",
        "raven_refill_block_root_cycles": int(os.environ.get(
            "LOOPSPEC_RAVEN_REFILL_BLOCK_ROOT_CYCLES", "0"
        )),
        "raven_reuse_stage0_cache": os.environ.get(
            "LOOPSPEC_RAVEN_REUSE_STAGE0_CACHE", "0"
        ) == "1",
        "raven_block_tail_max_lanes": int(os.environ.get(
            "LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_MAX_LANES", "0"
        )),
        "raven_block_net_cycle_gate": os.environ.get(
            "LOOPSPEC_RAVEN_Q1_BLOCK_NET_CYCLE_GATE", "1"
        ) == "1",
        "raven_block_cache_only": os.environ.get("LOOPSPEC_RAVEN_BLOCK_CACHE_ONLY", "1") == "1",
        "raven_block_merged_final_tail": os.environ.get("LOOPSPEC_RAVEN_BLOCK_MERGED_FINAL_TAIL", "0") == "1",
        "raven_block_merged_tail_max": int(os.environ.get("LOOPSPEC_RAVEN_BLOCK_MERGED_TAIL_MAX", "2")),
        "raven_ordinary_causal_wide": os.environ.get("LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE", "0") == "1",
        "raven_ordinary_causal_start": os.environ.get("LOOPSPEC_RAVEN_ORDINARY_CAUSAL_START", "block"),
        "raven_ordinary_causal_rows": os.environ.get("LOOPSPEC_RAVEN_ORDINARY_CAUSAL_ROWS", "0"),
        "raven_causal_block_policy": os.environ.get("LOOPSPEC_RAVEN_CAUSAL_BLOCK_POLICY", "legacy"),
        "raven_ordinary_patch_batches": os.environ.get("LOOPSPEC_RAVEN_ORDINARY_PATCH_BATCHES", "0"),
        "raven_ordinary_patch_rows": os.environ.get("LOOPSPEC_RAVEN_ORDINARY_PATCH_ROWS", "6"),
        "raven_ordinary_patch_window": os.environ.get("LOOPSPEC_RAVEN_ORDINARY_PATCH_WINDOW", "6"),
        "raven_ordinary_patch_policy": os.environ.get("LOOPSPEC_RAVEN_ORDINARY_PATCH_POLICY", "final"),
        "raven_ordinary_patch_fused": os.environ.get("LOOPSPEC_RAVEN_ORDINARY_PATCH_FUSED", "0"),
        "raven_ordinary_patch_capture": os.environ.get("LOOPSPEC_RAVEN_ORDINARY_PATCH_CAPTURE", "0"),
        "raven_ordinary_patch_graph_steps": os.environ.get("LOOPSPEC_RAVEN_ORDINARY_PATCH_GRAPH_STEPS", "4"),
        "raven_ordinary_coalesced_passes": os.environ.get("LOOPSPEC_RAVEN_ORDINARY_COALESCED_PASSES", "0"),
        "raven_ordinary_coalesced_min_rows": os.environ.get("LOOPSPEC_RAVEN_ORDINARY_COALESCED_MIN_ROWS", "16"),
        "ordinary_wait_ledger_dir": os.environ.get("LOOPSPEC_ORDINARY_WAIT_LEDGER_DIR"),
        "ordinary_wait_audit": os.environ.get("LOOPSPEC_ORDINARY_WAIT_AUDIT", "0"),
        "raven_block_terminal_output_only": os.environ.get("LOOPSPEC_RAVEN_BLOCK_TERMINAL_OUTPUT_ONLY", "0") == "1",
        "raven_ordinary_causal_birth_budget": (
            "full" if os.environ.get("LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS") == "full"
            else int(os.environ.get("LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS", "6"))),
        "raven_block_net_cycle_probe_interval": int(os.environ.get(
            "LOOPSPEC_RAVEN_BLOCK_NET_CYCLE_PROBE_INTERVAL", "0")),
        "raven_block_tail_frontier_advance": os.environ.get(
            "LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_FRONTIER_ADVANCE"
        ) == "1",
        "tree_warmup_tokens": args.tree_warmup_tokens,
        "breadth": args.breadth,
        "min_history_support": args.min_history_support,
        "min_mean_accepted": args.min_mean_accepted,
        "block_min_tokens": args.block_min_tokens,
        "history_span": args.history_span or 4,
        "history_chain": args.history_chain,
        "history_only": args.history_only,
        "block_bonus_prefetch": args.block_bonus_prefetch,
        "block_bonus_q2_overlap": args.block_bonus_q2_overlap,
        "block_bonus_wavefront": args.block_bonus_wavefront,
        "block_bonus_tree_cache": args.block_bonus_tree_cache,
        "deterministic_inference": args.deterministic_inference,
        "fp32_lm_head": args.fp32_lm_head,
        "model_dtype": args.model_dtype,
        "model_total_ut_steps": args.model_total_ut_steps,
        "triton_kv_splits": args.triton_kv_splits,
        "singleton_verify_attention": args.singleton_verify_attention,
        "tree_decode_attention": args.tree_decode_attention,
        "fixed_projection_width": int(os.environ.get("LOOPSPEC_FIXED_PROJECTION_WIDTH", "0")),
        "stable_projection": os.environ.get("LOOPSPEC_STABLE_PROJECTION") == "1",
        "stable_projection_kind": os.environ.get("LOOPSPEC_STABLE_PROJECTION_KIND", "both"),
        "disable_decode_cuda_graph": args.disable_decode_cuda_graph,
        "block_staggered": os.environ.get("LOOPSPEC_Q1_BLOCK_STAGGERED") == "1",
        "block_prepare_ahead": os.environ.get("LOOPSPEC_Q1_BLOCK_PREPARE_AHEAD") == "1",
        "block_parallel_tail": os.environ.get("LOOPSPEC_Q1_BLOCK_PARALLEL_TAIL") == "1",
        "block_adaptive_width": os.environ.get("LOOPSPEC_Q1_BLOCK_ADAPTIVE_WIDTH") == "1",
        "bonus_q2_early": os.environ.get("LOOPSPEC_Q1_BONUS_Q2_EARLY") == "1",
        "block_causal_verify": os.environ.get("LOOPSPEC_Q1_BLOCK_CAUSAL_GRAPH") == "1",
        "tree_rebalance16": os.environ.get("LOOPSPEC_Q1_TREE_REBALANCE16") == "1",
        "tree_layout": os.environ.get("LOOPSPEC_Q1_TREE_LAYOUT", "legacy"),
        "echo_update_levels": os.environ.get("LOOPSPEC_ECHO_UPDATE_LEVELS", ""),
        "echo_ordinary_q1_topk": os.environ.get("LOOPSPEC_ECHO_ORDINARY_Q1_TOPK", "0") == "1",
        "tree_expansion_breadth": int(os.environ.get(
            "LOOPSPEC_Q1_TREE_EXPANSION_BREADTH", str(args.breadth)
        )),
        "tree_spine_reserve": int(os.environ.get(
            "LOOPSPEC_Q1_TREE_SPINE_RESERVE", "4"
        )),
        "tree_shape_stats": os.environ.get("LOOPSPEC_Q1_TREE_SHAPE_STATS") == "1",
        "final_parent_inclusive": os.environ.get("LOOPSPEC_Q1_BLOCK_FINAL_PARENT_INCLUSIVE") == "1",
        "root_prefix_reuse": os.environ.get("LOOPSPEC_Q1_BLOCK_ROOT_PREFIX_REUSE") == "1",
        "root_reuse_start_stage": os.environ.get("LOOPSPEC_Q1_BLOCK_ROOT_REUSE_START_STAGE"),
        "final_parent_replace": os.environ.get("LOOPSPEC_Q1_BLOCK_FINAL_PARENT_REPLACE") == "1",
        "final_parent_prelaunch": os.environ.get("LOOPSPEC_Q1_BLOCK_FINAL_PARENT_PRELAUNCH") == "1",
        "final_parent_split": os.environ.get("LOOPSPEC_Q1_BLOCK_FINAL_PARENT_SPLIT") == "1",
        "final_parent_split_serial": os.environ.get("LOOPSPEC_Q1_BLOCK_FINAL_PARENT_SPLIT_SERIAL") == "1",
        "parent_async_readback": os.environ.get("LOOPSPEC_Q1_BLOCK_PARENT_ASYNC_READBACK") == "1",
        "final_parent_unsafe_commit": os.environ.get("LOOPSPEC_Q1_BLOCK_FINAL_PARENT_UNSAFE_COMMIT") == "1",
        "prompt_set": args.prompt_set,
        "prompt_manifest": str(args.prompt_manifest) if args.prompt_manifest else None,
        "ignore_eos": not args.respect_eos,
        "eos_token_ids": args.eos_token_ids,
        "prompt_count": len(prompts),
        "prompt_limit": args.prompt_limit,
        "prompt_ids": args.prompt_ids,
        "temperature": args.temperature,
        "sampling_seed": args.sampling_seed,
        "branch_overlay_delay_cycles_by_mode": {
            mode: 1 if mode == "online16commitdelay1"
            else 2 if mode == "online16commitdelay2"
            else 4 if mode == "online16commitdelay4"
            else 8 if mode == "online16commitdelay8"
            else 16 if mode == "online16commitdelay16"
            else 32 if mode == "online16commitdelay32" else 0
            for mode in args.modes
        },
        "gsm8k_arrow": str(args.gsm8k_arrow) if args.gsm8k_arrow else None,
    }, indent=2))
    url = f"http://127.0.0.1:{args.port}"
    if ready(url + "/health"):
        raise RuntimeError(f"port {args.port} already serves another process")
    env = os.environ.copy()
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(key, None)
    env.update({
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
        "LOOPSPEC_FORCE_NATIVE_ROPE": "1", "LOOPSPEC_DISABLE_JIT_KVCACHE": "1",
        "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
    })
    env.pop("LOOPSPEC_ECHO_Q1_HISTORY_SPAN", None)
    env.pop("LOOPSPEC_ECHO_Q1_HISTORY_CHAIN", None)
    env.pop("LOOPSPEC_Q1_TREE_OVERLAY_DELAY_CYCLES", None)
    if args.history_span:
        env["LOOPSPEC_ECHO_Q1_HISTORY_SPAN"] = str(args.history_span)
    if args.history_chain:
        env["LOOPSPEC_ECHO_Q1_HISTORY_CHAIN"] = "1"
    env.pop("LOOPSPEC_SINGLETON_VERIFY_ATTENTION", None)
    if args.singleton_verify_attention:
        env["LOOPSPEC_SINGLETON_VERIFY_ATTENTION"] = "1"
    env.pop("LOOPSPEC_TREE_DECODE_ATTENTION", None)
    if args.tree_decode_attention:
        env["LOOPSPEC_TREE_DECODE_ATTENTION"] = "1"
    all_results: dict[str, list[dict]] = {}

    for mode in args.modes:
        overlay_delay_cycles = (
            1 if mode == "online16commitdelay1"
            else 2 if mode == "online16commitdelay2"
            else 4 if mode == "online16commitdelay4"
            else 8 if mode == "online16commitdelay8"
            else 16 if mode == "online16commitdelay16"
            else 32 if mode == "online16commitdelay32" else 0
        )
        env.pop("LOOPSPEC_Q1_TREE_OVERLAY_DELAY_CYCLES", None)
        if overlay_delay_cycles:
            env["LOOPSPEC_Q1_TREE_OVERLAY_DELAY_CYCLES"] = str(
                overlay_delay_cycles
            )
        mode_dir = output / mode
        mode_dir.mkdir(exist_ok=True)
        mode_env = env.copy()
        mode_env["TVM_FFI_CACHE_DIR"] = str(mode_dir / "tvm_ffi_cache")
        Path(mode_env["TVM_FFI_CACHE_DIR"]).mkdir(exist_ok=True)
        if mode in ("native", "native_sglang"):
            # These controls are only meaningful when the ECHO tree is active.
            # In particular, REBALANCE16 requires --echo-q1-tree-nodes and
            # would otherwise make the native LoopSpec executor fail at init.
            for key in (
                "LOOPSPEC_Q1_TREE_REBALANCE16",
                "LOOPSPEC_Q1_TREE_EXPANSION_BREADTH",
                "LOOPSPEC_Q1_TREE_SPINE_RESERVE",
                "LOOPSPEC_Q1_TREE_SHAPE_STATS",
                "LOOPSPEC_Q1_TREE_BLOCK_READY_GATE",
                "LOOPSPEC_Q1_TREE_OVERLAY_DELAY_CYCLES",
            ):
                mode_env.pop(key, None)
        command = [
            "timeout", "--signal=TERM", "--kill-after=30s", f"{args.server_timeout}s",
            str(repo / ".venv/bin/python"), "-m", "sglang_recurrent.server",
            "--model", args.model, "--host", "127.0.0.1",
            "--port", str(args.port), "--random-seed", "0",
        ]
        if mode != "native_sglang":
            # `native` is the unmodified LoopSpec pipeline. The explicit
            # native_sglang mode uses the standard recurrent SGLang scheduler.
            command += ["--loopspec", "--first", str(args.first)]
            if not disable_q2:
                command += ["--second", str(args.second)]
        if args.deterministic_inference:
            command.append("--enable-deterministic-inference")
        if args.fp32_lm_head:
            command.append("--enable-fp32-lm-head")
        if args.model_dtype:
            command += ["--dtype", args.model_dtype]
        if args.mem_fraction_static is not None:
            command += ["--mem-fraction-static", str(args.mem_fraction_static)]
        if args.context_length is not None:
            command += ["--context-length", str(args.context_length)]
        if args.prefill_buffer_tokens is not None:
            if args.prefill_buffer_tokens < 1:
                raise ValueError('prefill buffer capacity must be positive')
            command += ["--chunked-prefill-size", str(args.prefill_buffer_tokens)]
        if args.model_total_ut_steps is not None:
            command += [
                "--json-model-override-args",
                json.dumps({"total_ut_steps": args.model_total_ut_steps}),
            ]
        if args.triton_kv_splits is not None:
            command += ["--triton-attention-num-kv-splits", str(args.triton_kv_splits)]
        if args.disable_decode_cuda_graph:
            command.append("--disable-decode-cuda-graph")
        if args.decode_graph_max_bs is not None:
            command += ["--cuda-graph-max-bs-decode", str(args.decode_graph_max_bs)]
        if mode not in ("native", "native_sglang"):
            command += [
                "--echo-ngram", "4", "--echo-max-breadth", str(args.breadth),
                "--echo-q1-tree-nodes", (
                    str(args.tree_nodes) if args.tree_nodes is not None
                    else "32" if mode in {
                        "online32", "online32early", "online32block", "online32commit",
                        "online32nogate", "online32commitnogate", "static32",
                        "online32adaptive", "online32adaptivecommit",
                        "online32adaptiveblock",
                        "online32commitgate3",
                        "online32commitgate3min4",
                        "online32commitgate4",
                        "online32commitgate4min6",
                        "online32commitgate5",
                        "online32gate4", "online32gate4target",
                        "online32commitgate4target",
                    }
                    else "16" if mode in (
                        "online16", "online16block", "online16commit", "online16adaptive",
                        "online16commitgate4", "online16commitgate4min4",
                        "online16commitngram", "online16commitlogits",
                        "online16commitlogitsfinal",
                        "online16commitdelay1", "online16commitdelay2",
                        "online16commitdelay4", "online16commitdelay8",
                        "online16commitdelay16", "online16commitdelay32",
                    )
                    else "12" if mode == "online12"
                    else "8" if mode in ("online8", "online8commit")
                    else "4" if mode == "online4" else "2"
                ),
                "--echo-q1-tree-depth", str(args.tree_depth),
                "--echo-q1-tree-min-history-support", str(args.min_history_support),
                "--echo-q1-tree-min-mean-accepted",
                str(args.min_mean_accepted) if args.min_mean_accepted is not None
                else "1" if mode == "online32nogate"
                else "5" if mode == "online32commitgate5"
                else "4" if mode in (
                    "online32commitgate4", "online32commitgate4min6",
                    "online32commitgate4target",
                    "online16commitgate4",
                    "online16commitgate4min4",
                    "online32gate4", "online32gate4target",
                )
                else "3" if mode in ("online32commitgate3", "online32commitgate3min4")
                else "2",
                "--echo-q1-tree-warmup-tokens", str(args.tree_warmup_tokens),
            ]
            if mode in (
                "online32adaptive", "online32adaptivecommit", "online32adaptiveblock",
                "online16adaptive",
            ):
                command.append("--echo-q1-tree-adaptive-budget")
            if mode in (
                "online32gate4target", "online32commitgate4target",
                "online16commitlogitsfinal",
            ):
                command.append("--echo-q1-tree-target-logits")
            if mode in ("static2", "static32"):
                command.append("--echo-q1-tree-static-memory")
            elif mode in ("history2", "online16commitngram") or args.history_only:
                command.append("--echo-q1-tree-history-only")
            elif args.committed_logits_only or mode in ("online16commitlogits", "online16commitlogitsfinal"):
                command.append("--echo-q1-tree-committed-logits-only")
            if mode == "online2q2":
                command.append("--echo-q2-tree-prefetch")
            elif mode == "online32early":
                command.append("--echo-q1-tree-early-launch")
            if args.raven_parallel_tree:
                command.append("--echo-raven-parallel-tree")
            if mode in (
                "online32block", "online16block", "online32adaptiveblock",
                "online32commit", "online32commitnogate",
                "online32commitgate3",
                "online32commitgate3min4",
                "online32commitgate4",
                "online32commitgate4target",
                "online32commitgate4min6",
                "online32commitgate5",
                "online16commitgate4",
                "online16commitgate4min4",
                "online16commitngram", "online16commitlogits",
                "online16commitlogitsfinal",
                "online16commitdelay1", "online16commitdelay2",
                "online16commitdelay4", "online16commitdelay8",
                "online16commitdelay16", "online16commitdelay32",
                "online8commit", "online16commit", "online32adaptivecommit",
            ):
                command.append("--echo-q1-block-consume")
                command += [
                    "--echo-q1-block-min-tokens",
                    str(args.block_min_tokens) if args.block_min_tokens is not None
                    else "2" if mode == "online32commitnogate"
                    else "4" if mode in (
                        "online32commitgate3min4", "online16commitgate4min4",
                    )
                    else "6" if mode == "online32commitgate4min6"
                    else str(max(2, args.tree_depth - 1)),
                    "--echo-q1-block-min-acceptance-ratio",
                    "0" if mode == "online32commitnogate" else "0.75",
                ]
                if mode in (
                    "online32commit", "online32commitnogate",
                    "online32commitgate3",
                    "online32commitgate3min4",
                    "online32commitgate4",
                    "online32commitgate4target",
                    "online32commitgate4min6",
                    "online32commitgate5",
                    "online16commitgate4",
                    "online16commitgate4min4",
                    "online16commitngram", "online16commitlogits",
                    "online16commitlogitsfinal",
                    "online16commitdelay1", "online16commitdelay2",
                    "online16commitdelay4", "online16commitdelay8",
                    "online16commitdelay16", "online16commitdelay32",
                    "online8commit", "online16commit", "online32adaptivecommit",
                ):
                    command.append("--echo-q1-block-commit")
                    if args.block_bonus_prefetch:
                        command.append("--echo-q1-block-bonus-prefetch")
                    if args.block_bonus_q2_overlap:
                        command.append("--echo-q1-block-bonus-q2-overlap")
                    if args.block_bonus_wavefront:
                        command.append("--echo-q1-block-bonus-wavefront")
                    if args.block_bonus_tree_cache:
                        command.append("--echo-q1-block-bonus-tree-cache")
        records: list[dict] = []
        progress_path = mode_dir / "progress.jsonl"
        progress_path.write_text("")
        print(f"starting {mode}: {command[-12:]}", flush=True)
        with (mode_dir / "server.log").open("w") as log:
            process = subprocess.Popen(
                command, cwd=repo, env=mode_env, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                for _ in range(300):
                    if ready(url + "/health"):
                        break
                    if process.poll() is not None:
                        raise RuntimeError(f"{mode} server exited early; inspect {mode_dir / 'server.log'}")
                    time.sleep(1)
                else:
                    raise TimeoutError(f"{mode} server not ready after 300 seconds")
                for repeat in range(args.rounds):
                    for prompt_id, prompt in prompt_items:
                        for length in args.lengths:
                            payload = {
                                "rid": "echo-q1-" + uuid.uuid4().hex,
                                "sampling_params": {
                                    "max_new_tokens": length, "temperature": args.temperature,
                                    "top_p": 1.0,
                                    "top_k": -1,
                                    "sampling_seed": args.sampling_seed + repeat * len(prompts) + prompt_id,
                                    "ignore_eos": not args.respect_eos,
                                },
                            }
                            if args.respect_eos and args.eos_token_ids:
                                payload["sampling_params"]["stop_token_ids"] = args.eos_token_ids
                            if manifest_rows is not None:
                                payload["input_ids"] = manifest_rows[prompt_id]["input_ids"]
                                # Optional task-owned stop strings, shared by all arms.
                                # Ordinary prompt manifests retain their old behavior.
                                until = manifest_rows[prompt_id].get("until")
                                if until is not None:
                                    if (not isinstance(until, list)
                                            or any(not isinstance(s, str) or not s for s in until)):
                                        raise ValueError("manifest until must be a list of nonempty strings")
                                    payload["sampling_params"]["stop"] = until
                            elif replay_prefix is None:
                                payload["text"] = prompt
                            else:
                                payload["input_ids"] = replay_prefix
                            if args.save_output_ids:
                                payload["return_prompt_token_ids"] = True
                            started = time.perf_counter()
                            response = http_json(url + "/generate", payload, timeout=args.request_timeout)
                            if response.get("meta_info", {}).get("id") != payload["rid"]:
                                raise RuntimeError("server response changed the benchmark request identity")
                            output_text = response.get("text", "")
                            record = {
                                "request_id": payload["rid"],
                                "round": repeat, "prompt_id": prompt_id, "length": length,
                                "wall_seconds": time.perf_counter() - started,
                                "completion_tokens": response.get("meta_info", {}).get("completion_tokens"),
                                "requested_tokens": length,
                                "ignore_eos": not args.respect_eos,
                                "finish_reason": response.get("meta_info", {}).get("finish_reason"),
                                "full_length": response.get("meta_info", {}).get("completion_tokens") == length,
                                "text_sha256": hashlib.sha256(output_text.encode()).hexdigest(),
                                "text": output_text,
                            }
                            if args.save_output_ids:
                                record["output_ids"] = response.get("output_ids")
                                record["prompt_token_ids"] = response.get(
                                    "prompt_token_ids",
                                    response.get("meta_info", {}).get("prompt_token_ids"),
                                )
                            records.append(record)
                            with progress_path.open("a") as progress:
                                progress.write(json.dumps(record, ensure_ascii=False) + "\n")
                                progress.flush()
                            print(
                                f"{mode} round={repeat} prompt={prompt_id} length={length} "
                                f"completion={record['completion_tokens']} wall={record['wall_seconds']:.2f}s",
                                flush=True,
                            )
                rows = metrics_from_log(mode_dir / "server.log", len(records),
                    request_ids=[record["request_id"] for record in records])
                attach_metrics(records, rows)
                all_results[mode] = records
                (mode_dir / "requests.json").write_text(
                    json.dumps(records, ensure_ascii=False, indent=2)
                )
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
        for _ in range(30):
            if not ready(url + "/health"):
                break
            time.sleep(1)

    summary: dict[str, dict] = {}
    native_mode = "native_sglang" if "native_sglang" in all_results else "native"
    native = {
        (row["round"], row["prompt_id"], row["length"]): row
        for row in all_results.get(native_mode, [])
    }
    for mode, rows in all_results.items():
        by_length = {}
        for length in args.lengths:
            group = [row for row in rows if row["length"] == length]
            parity_details = None
            if native and all(row.get("output_ids") is not None for row in group):
                parity_details = []
                for row in group:
                    reference = native[(row["round"], row["prompt_id"], length)].get("output_ids")
                    if reference is None:
                        parity_details = None
                        break
                    candidate = row["output_ids"]
                    mismatch = first_output_id_mismatch(reference, candidate)
                    if mismatch is not None:
                        parity_details.append({
                            "round": row["round"],
                            "prompt_id": row["prompt_id"],
                            "first_mismatch": mismatch,
                            "native_id": reference[mismatch] if mismatch < len(reference) else None,
                            "candidate_id": candidate[mismatch] if mismatch < len(candidate) else None,
                        })
            decode_rates = [
                row["metrics"]["decode_tok_s"]
                for row in group
                if row["metrics"].get("decode_tok_s") is not None
            ]
            decode_seconds = sum(
                row["metrics"]["decode_seconds"] for row in group
            )
            by_length[length] = {
                "requests": len(group),
                "full_length_requests": sum(row.get("completion_tokens") == length for row in group),
                "median_decode_tok_s": (
                    statistics.median(decode_rates) if decode_rates else None
                ),
                "aggregate_decode_tok_s": (
                    sum(row["metrics"]["decode_tokens"] for row in group)
                    / decode_seconds if decode_seconds > 0 else None
                ),
                "tree_calls": sum(row["metrics"].get("q1_tree_calls", 0) for row in group),
                "tree_paths_ge_block_min": sum(
                    row["metrics"].get("q1_tree_paths_ge_block_min", 0) for row in group
                ),
                "tree_parent_q1_selected": sum(
                    row["metrics"].get("q1_tree_parent_q1_selected", 0) for row in group
                ),
                "tree_parent_q1_selected_long": sum(
                    row["metrics"].get("q1_tree_parent_q1_selected_long", 0) for row in group
                ),
                "tree_accepted": sum(row["metrics"].get("q1_tree_accepted", 0) for row in group),
                "tree_rebalance16": any(
                    row["metrics"].get("q1_tree_rebalance16", 0) for row in group
                ),
                "tree_expansion_breadth": max(
                    (row["metrics"].get("q1_tree_expansion_breadth", 0)
                     for row in group), default=0
                ),
                "tree_spine_reserve": max(
                    (row["metrics"].get("q1_tree_spine_reserve", 0)
                     for row in group), default=0
                ),
                "tree_shape_calls": sum(
                    row["metrics"].get("q1_tree_shape_calls", 0) for row in group
                ),
                "tree_shape_initial_nodes": sum(
                    row["metrics"].get("q1_tree_shape_initial_nodes", 0)
                    for row in group
                ),
                "tree_shape_main_spine_nodes": sum(
                    row["metrics"].get("q1_tree_shape_main_spine_nodes", 0)
                    for row in group
                ),
                "tree_shape_non_spine_nodes": sum(
                    row["metrics"].get("q1_tree_shape_non_spine_nodes", 0)
                    for row in group
                ),
                "tree_shape_branching_points": sum(
                    row["metrics"].get("q1_tree_shape_branching_points", 0)
                    for row in group
                ),
                "tree_shape_leaf_nodes": sum(
                    row["metrics"].get("q1_tree_shape_leaf_nodes", 0)
                    for row in group
                ),
                "tree_shape_max_depth": sum(
                    row["metrics"].get("q1_tree_shape_max_depth", 0)
                    for row in group
                ),
                "tree_spine_added_nodes": sum(
                    row["metrics"].get("q1_tree_spine_added_nodes", 0)
                    for row in group
                ),
                "tree_nodes": sum(row["metrics"].get("q1_tree_nodes", 0) for row in group),
                "tree_target_rows": sum(
                    row["metrics"].get("q1_tree_target_rows", 0) for row in group
                ),
                "tree_budget_probes": sum(
                    row["metrics"].get("q1_tree_budget_probes", 0) for row in group
                ),
                "tree_budget_promotions": sum(
                    row["metrics"].get("q1_tree_budget_promotions", 0) for row in group
                ),
                "tree_budget_demotions": sum(
                    row["metrics"].get("q1_tree_budget_demotions", 0) for row in group
                ),
                "tree_reused_rows": sum(row["metrics"].get("q1_tree_reused_rows", 0) for row in group),
                "tree_gpu_seconds": sum(row["metrics"].get("q1_tree_gpu_seconds", 0) for row in group),
                "tree_gpu_model_seconds": sum(
                    row["metrics"].get("q1_tree_gpu_model_seconds", 0) for row in group
                ),
                "tree_pre_gpu_seconds": sum(
                    row["metrics"].get("q1_tree_pre_gpu_seconds", 0) for row in group
                ),
                "tree_recurrent_gpu_seconds": sum(
                    row["metrics"].get("q1_tree_recurrent_gpu_seconds", 0)
                    for row in group
                ),
                "tree_post_gpu_seconds": sum(
                    row["metrics"].get("q1_tree_post_gpu_seconds", 0) for row in group
                ),
                "tree_gpu_select_seconds": sum(
                    row["metrics"].get("q1_tree_gpu_select_seconds", 0) for row in group
                ),
                "tree_gpu_before_role_seconds": sum(
                    row["metrics"].get("q1_tree_gpu_before_role_seconds", 0)
                    for row in group
                ),
                "tree_gpu_overlap_seconds": sum(
                    row["metrics"].get("q1_tree_gpu_overlap_seconds", 0) for row in group
                ),
                "tree_gpu_after_role_seconds": sum(
                    row["metrics"].get("q1_tree_gpu_after_role_seconds", 0)
                    for row in group
                ),
                "tree_host_wait_seconds": sum(
                    row["metrics"].get("q1_tree_host_wait_seconds", 0) for row in group
                ),
                "decision_read_host_seconds": sum(
                    row["metrics"].get("decision_read_host_seconds", 0)
                    for row in group
                ),
                "decision_read_sync_wait_seconds": sum(
                    row["metrics"].get("decision_read_sync_wait_seconds", 0)
                    for row in group
                ),
                "decision_read_cpu_after_sync_seconds": sum(
                    row["metrics"].get("decision_read_cpu_after_sync_seconds", 0)
                    for row in group
                ),
                "tree_launch_host_seconds": sum(
                    row["metrics"].get("q1_tree_launch_host_seconds", 0)
                    for row in group
                ),
                "tree_finish_host_seconds": sum(
                    row["metrics"].get("q1_tree_finish_host_seconds", 0)
                    for row in group
                ),
                "tree_skipped_low_yield": sum(
                    row["metrics"].get("q1_tree_skipped_low_yield", 0) for row in group
                ),
                "tree_skipped_low_support": sum(
                    row["metrics"].get("q1_tree_skipped_low_support", 0) for row in group
                ),
                "tree_yield_probes": sum(
                    row["metrics"].get("q1_tree_yield_probes", 0) for row in group
                ),
                "pipeline_cycles": sum(row["metrics"].get("pipeline_cycles", 0) for row in group),
                "pre_rows": sum(row["metrics"].get("pre_rows", 0) for row in group),
                "recurrent_rows": sum(row["metrics"].get("recurrent_rows", 0) for row in group),
                "post_rows": sum(row["metrics"].get("post_rows", 0) for row in group),
                "q1_block_calls": sum(row["metrics"].get("q1_block_calls", 0) for row in group),
                "q1_block_fused_root_final": max(
                    row["metrics"].get("q1_block_fused_root_final", 0)
                    for row in group
                ),
                "q1_block_fused_root_final_calls": sum(
                    row["metrics"].get("q1_block_fused_root_final_calls", 0)
                    for row in group
                ),
                "q1_block_adaptive_width": max(
                    row["metrics"].get("q1_block_adaptive_width", 0) for row in group
                ),
                "q1_block_adaptive_width_calls": sum(
                    row["metrics"].get("q1_block_adaptive_width_calls", 0)
                    for row in group
                ),
                "q1_block_adaptive_rows_saved": sum(
                    row["metrics"].get("q1_block_adaptive_rows_saved", 0)
                    for row in group
                ),
                "q1_block_adaptive_width_probes": sum(
                    row["metrics"].get("q1_block_adaptive_width_probes", 0)
                    for row in group
                ),
                "q1_block_staggered": max(
                    row["metrics"].get("q1_block_staggered", 0) for row in group
                ),
                "q1_block_bonus_early_wavefront": max(
                    row["metrics"].get("q1_block_bonus_early_wavefront", 0)
                    for row in group
                ),
                "q1_block_early_prefix_calls": sum(
                    row["metrics"].get("q1_block_early_prefix_calls", 0)
                    for row in group
                ),
                "q1_block_stage3_compared": sum(
                    row["metrics"].get("q1_block_stage3_compared", 0) for row in group
                ),
                "q1_block_stage3_token_matches": sum(
                    row["metrics"].get("q1_block_stage3_token_matches", 0)
                    for row in group
                ),
                "q1_block_stage3_token_mismatches": sum(
                    row["metrics"].get("q1_block_stage3_token_mismatches", 0)
                    for row in group
                ),
                "q1_block_accepted": sum(row["metrics"].get("q1_block_accepted", 0) for row in group),
                "q1_block_ready_at_parent_selection": sum(
                    row["metrics"].get("q1_block_ready_at_parent_selection", 0)
                    for row in group
                ),
                "q1_block_pending_at_parent_selection": sum(
                    row["metrics"].get("q1_block_pending_at_parent_selection", 0)
                    for row in group
                ),
                "q1_block_final_full_accept_calls": sum(
                    row["metrics"].get("q1_block_final_full_accept_calls", 0)
                    for row in group
                ),
                "q1_block_bonus_attempts": sum(
                    row["metrics"].get("q1_block_bonus_attempts", 0) for row in group
                ),
                "q1_block_bonus_full_accepts": sum(
                    row["metrics"].get("q1_block_bonus_full_accepts", 0) for row in group
                ),
                "q1_block_bonus_token_matches": sum(
                    row["metrics"].get("q1_block_bonus_token_matches", 0) for row in group
                ),
                "q1_block_bonus_promotions": sum(
                    row["metrics"].get("q1_block_bonus_promotions", 0) for row in group
                ),
                "q1_block_bonus_deferred_for_wavefront": sum(
                    row["metrics"].get("q1_block_bonus_deferred_for_wavefront", 0)
                    for row in group
                ),
                "q1_block_bonus_q2_advances": sum(
                    row["metrics"].get("q1_block_bonus_q2_advances", 0) for row in group
                ),
                "q1_block_bonus_q2_promotions": sum(
                    row["metrics"].get("q1_block_bonus_q2_promotions", 0) for row in group
                ),
                "q1_block_bonus_wavefront_attempts": sum(
                    row["metrics"].get("q1_block_bonus_wavefront_attempts", 0) for row in group
                ),
                "q1_block_bonus_wavefront_promotions": sum(
                    row["metrics"].get("q1_block_bonus_wavefront_promotions", 0) for row in group
                ),
                "q1_block_bonus_continuation_gpu_seconds": sum(
                    row["metrics"].get("q1_block_bonus_continuation_gpu_seconds", 0)
                    for row in group
                ),
                "q1_block_bonus_continuation_overlap_gpu_seconds": sum(
                    row["metrics"].get("q1_block_bonus_continuation_overlap_gpu_seconds", 0)
                    for row in group
                ),
                "q1_block_bonus_continuation_host_seconds": sum(
                    row["metrics"].get("q1_block_bonus_continuation_host_seconds", 0)
                    for row in group
                ),
                "q1_block_bonus_continuation_read_wait_seconds": sum(
                    row["metrics"].get("q1_block_bonus_continuation_read_wait_seconds", 0)
                    for row in group
                ),
                "q1_block_bonus_q2_early": any(
                    row["metrics"].get("q1_block_bonus_q2_early", 0)
                    for row in group
                ),
                "q1_block_bonus_q2_early_calls": sum(
                    row["metrics"].get("q1_block_bonus_q2_early_calls", 0)
                    for row in group
                ),
                "q1_block_bonus_q2_early_gpu_seconds": sum(
                    row["metrics"].get("q1_block_bonus_q2_early_gpu_seconds", 0)
                    for row in group
                ),
                "q1_block_causal_verify": any(
                    row["metrics"].get("q1_block_causal_verify", 0)
                    for row in group
                ),
                "q1_block_bonus_skipped_no_q1_parent": sum(
                    row["metrics"].get("q1_block_bonus_skipped_no_q1_parent", 0)
                    for row in group
                ),
                "q1_block_bonus_skipped_low_yield": sum(
                    row["metrics"].get("q1_block_bonus_skipped_low_yield", 0)
                    for row in group
                ),
                "q1_block_suspended_lanes": sum(
                    row["metrics"].get("q1_block_suspended_lanes", 0) for row in group
                ),
                "q1_block_loop_count": max(
                    (row["metrics"].get("q1_block_loop_count", 0) for row in group),
                    default=0,
                ),
                "q1_block_final_stage": max(
                    (row["metrics"].get("q1_block_final_stage", 0) for row in group),
                    default=0,
                ),
                "q1_block_middle_graphs_per_block": max(
                    (
                        row["metrics"].get("q1_block_middle_graphs_per_block", 0)
                        for row in group
                    ),
                    default=0,
                ),
                "raven_block_wavefront_candidate_count": sum(
                    row["metrics"].get("raven_block_wavefront_candidate_count", 0)
                    for row in group
                ),
                "raven_block_wavefront_reuse_count": sum(
                    row["metrics"].get("raven_block_wavefront_reuse_count", 0)
                    for row in group
                ),
                "raven_block_wavefront_reuse_stage_sum": sum(
                    row["metrics"].get("raven_block_wavefront_reuse_stage_sum", 0)
                    for row in group
                ),
                "raven_block_tail_attempts": sum(
                    row["metrics"].get("raven_block_tail_attempts", 0)
                    for row in group
                ),
                "raven_block_tail_commits": sum(
                    row["metrics"].get("raven_block_tail_commits", 0)
                    for row in group
                ),
                "raven_block_tail_overlap_attempts": sum(
                    row["metrics"].get("raven_block_tail_overlap_attempts", 0)
                    for row in group
                ),
                "raven_block_tail_overlap_queued": sum(
                    row["metrics"].get("raven_block_tail_overlap_queued", 0)
                    for row in group
                ),
                "raven_block_tail_overlap_seconds": sum(
                    row["metrics"].get("raven_block_tail_overlap_seconds", 0.0)
                    for row in group
                ),
                "raven_block_net_cycle_gate": any(
                    row["metrics"].get("raven_block_net_cycle_gate", 0)
                    for row in group
                ),
                "raven_block_net_cycle_gate_calls": sum(
                    row["metrics"].get("raven_block_net_cycle_gate_calls", 0)
                    for row in group
                ),
                "raven_block_net_cycle_gate_skips": sum(
                    row["metrics"].get("raven_block_net_cycle_gate_skips", 0)
                    for row in group
                ),
                **{
                    key: sum(row["metrics"].get(key, 0) for row in group)
                    for key in (
                        "raven_block_target_core_rows",
                        "raven_block_target_core_launches",
                        "raven_block_target_post_rows",
                        "raven_block_cached_kv_slot_reads",
                        "raven_block_cached_kv_readback_batches",
                        "raven_block_stage0_cache_reuse_count",
                        "raven_private_staircase_builds",
                        "raven_private_staircase_promotions",
                        "raven_private_staircase_rejections",
                        "raven_private_staircase_core_rows",
                        "raven_private_staircase_launches",
                        "raven_private_staircase_advance_stages",
                        "raven_private_staircase_build_seconds",
                        "raven_private_staircase_q1_births",
                        "raven_private_staircase_snapshot_copies",
                        "raven_private_staircase_writeback_copies",
                        "raven_private_staircase_tasks_prepared",
                        "raven_private_staircase_tasks_enqueued",
                        "raven_private_staircase_tasks_completed",
                        "raven_private_staircase_tasks_discarded",
                        "raven_private_staircase_tasks_stale",
                        "raven_private_staircase_readback_batches",
                        "raven_private_staircase_async_jobs",
                        "raven_private_staircase_async_rows",
                        "raven_private_staircase_async_consumed",
                        "raven_private_staircase_async_kv_waits",
                        "raven_private_staircase_async_state_waits",
                        "raven_private_staircase_async_q2_deferred",
                        "raven_private_staircase_async_q2_batches",
                        "raven_private_staircase_async_q2_rows",
                        "raven_private_staircase_async_q2_births",
                        "raven_private_staircase_async_q2_stale",
                        "raven_private_staircase_async_q2_wait_host_seconds",
                        "raven_private_staircase_async_block_window_jobs",
                        "raven_private_staircase_async_block_window_rows",
                        "raven_private_staircase_async_block_window_no_kv",
                        "raven_private_staircase_async_block_window_extra_jobs",
                        "raven_private_staircase_async_role_window_jobs",
                        "raven_private_staircase_async_role_window_rows",
                        "raven_private_staircase_async_role_window_skipped",
                        "raven_private_staircase_async_late_q2_birth_rows",
                        "raven_private_staircase_async_overlap_block_seconds",
                        "raven_block_core_group_launches",
                        "raven_block_core_group_rows",
                        "raven_private_staircase_async_gpu_seconds",
                        "raven_private_staircase_async_overlap_seconds",
                        "raven_private_staircase_async_consumer_wait_seconds",
                        "raven_private_staircase_async_overlap_normal_seconds",
                        "raven_private_staircase_async_overlap_tree_seconds",
                        "raven_private_staircase_async_normal_extra_launches",
                        "raven_private_staircase_private_ring_launches",
                        "raven_private_staircase_prepare_host_seconds",
                        "raven_private_staircase_enqueue_host_seconds",
                        "raven_private_staircase_snapshot_host_seconds",
                        "raven_private_staircase_wait_host_seconds",
                        "raven_private_staircase_readback_host_seconds",
                        "raven_private_staircase_install_host_seconds",
                        "raven_private_staircase_publish_host_seconds",
                    )
                },
                "raven_block_net_cycle_gate_probes": sum(
                    row["metrics"].get("raven_block_net_cycle_gate_probes", 0)
                    for row in group
                ),
                "raven_block_net_cycle_estimate_sum": sum(
                    row["metrics"].get("raven_block_net_cycle_estimate_sum", 0)
                    for row in group
                ),
                "raven_block_net_cycle_remaining_sum": sum(
                    row["metrics"].get("raven_block_net_cycle_remaining_sum", 0)
                    for row in group
                ),
                "raven_block_net_cycle_verify_sum": sum(
                    row["metrics"].get("raven_block_net_cycle_verify_sum", 0)
                    for row in group
                ),
                "raven_block_net_cycle_stage_sum": sum(
                    row["metrics"].get("raven_block_net_cycle_stage_sum", 0)
                    for row in group
                ),
                "q1_block_prefix_gpu_seconds": sum(
                    row["metrics"].get("q1_block_prefix_gpu_seconds", 0) for row in group
                ),
                "q1_block_stage1_gpu_seconds": sum(
                    row["metrics"].get("q1_block_stage1_gpu_seconds", 0)
                    for row in group
                ),
                "q1_block_stage2_gpu_seconds": sum(
                    row["metrics"].get("q1_block_stage2_gpu_seconds", 0)
                    for row in group
                ),
                "q1_block_stage3_gpu_seconds": sum(
                    row["metrics"].get("q1_block_stage3_gpu_seconds", 0)
                    for row in group
                ),
                "q1_block_final_parent_gpu_seconds": sum(
                    row["metrics"].get("q1_block_final_parent_gpu_seconds", 0)
                    for row in group
                ),
                "q1_block_root_reused_rows": sum(
                    row["metrics"].get("q1_block_root_reused_rows", 0)
                    for row in group
                ),
                "q1_block_final_parent_lead_seconds": sum(
                    row["metrics"].get("q1_block_final_parent_lead_seconds", 0)
                    for row in group
                ),
                "q1_block_parent_decision_wait_seconds": sum(
                    row["metrics"].get("q1_block_parent_decision_wait_seconds", 0)
                    for row in group
                ),
                "q1_block_parallel_tail": any(
                    row["metrics"].get("q1_block_parallel_tail", 0) for row in group
                ),
                "q1_block_parallel_tail_calls": sum(
                    row["metrics"].get("q1_block_parallel_tail_calls", 0)
                    for row in group
                ),
                "q1_block_two_cycle_overlap_gpu_seconds": sum(
                    row["metrics"].get("q1_block_two_cycle_overlap_gpu_seconds", 0)
                    for row in group
                ),
                "q1_block_between_cycles_gpu_seconds": sum(
                    row["metrics"].get("q1_block_between_cycles_gpu_seconds", 0)
                    for row in group
                ),
                "q1_block_prepare_host_seconds": sum(
                    row["metrics"].get("q1_block_prepare_host_seconds", 0)
                    for row in group
                ),
                "q1_block_launch_host_seconds": sum(
                    row["metrics"].get("q1_block_launch_host_seconds", 0)
                    for row in group
                ),
                "q1_block_before_role_gpu_seconds": sum(
                    row["metrics"].get("q1_block_before_role_gpu_seconds", 0)
                    for row in group
                ),
                "q1_block_after_role_gpu_seconds": sum(
                    row["metrics"].get("q1_block_after_role_gpu_seconds", 0)
                    for row in group
                ),
                "q1_block_host_wait_seconds": sum(
                    row["metrics"].get("q1_block_host_wait_seconds", 0)
                    for row in group
                ),
                "q1_block_skipped_short_path": sum(
                    row["metrics"].get("q1_block_skipped_short_path", 0)
                    for row in group
                ),
                "q1_block_skipped_low_yield": sum(
                    row["metrics"].get("q1_block_skipped_low_yield", 0)
                    for row in group
                ),
                "q1_block_yield_probes": sum(
                    row["metrics"].get("q1_block_yield_probes", 0)
                    for row in group
                ),
                "q1_block_overlap_gpu_seconds": sum(
                    row["metrics"].get("q1_block_overlap_gpu_seconds", 0) for row in group
                ),
                "first_accept": sum(row["metrics"].get("first_accept", 0) for row in group),
                "q2_tree_calls": sum(row["metrics"].get("q2_tree_calls", 0) for row in group),
                "q2_reused_rows": sum(row["metrics"].get("q2_tree_reused_rows", 0) for row in group),
                "q2_tree_seconds": sum(row["metrics"].get("q2_tree_seconds", 0) for row in group),
                "topk_staged": sum(row["metrics"].get("q1_tree_topk_staged", 0) for row in group),
                "topk_promoted": sum(row["metrics"].get("q1_tree_topk_promoted", 0) for row in group),
                "committed_logits_only": any(
                    row["metrics"].get("q1_tree_committed_logits_only", 0)
                    for row in group
                ),
                "branch_logit_overlay_enabled": any(
                    row["metrics"].get("q1_tree_branch_logit_overlay", 0)
                    for row in group
                ),
                "branch_overlay_delay_cycles": max(
                    (
                        row["metrics"].get(
                            "q1_tree_branch_overlay_delay_cycles", 0
                        )
                        for row in group
                    ),
                    default=0,
                ),
                "context_refill_nodes": sum(
                    row["metrics"].get("q1_tree_context_refill_nodes", 0)
                    for row in group
                ),
                "context_cache_hits": sum(
                    row["metrics"].get("q1_tree_context_cache_hits", 0)
                    for row in group
                ),
                "branch_overlay_hits": sum(
                    row["metrics"].get("q1_tree_branch_overlay_hits", 0)
                    for row in group
                ),
                "branch_overlay_delayed_skips": sum(
                    row["metrics"].get(
                        "q1_tree_branch_overlay_delayed_skips", 0
                    ) for row in group
                ),
                "branch_overlay_no_committed_row_hits": sum(
                    row["metrics"].get(
                        "q1_tree_branch_overlay_no_committed_row_hits", 0
                    ) for row in group
                ),
                "branch_overlay_redundant_hits": sum(
                    row["metrics"].get(
                        "q1_tree_branch_overlay_redundant_hits", 0
                    ) for row in group
                ),
                "branch_overlay_conflicting_hits": sum(
                    row["metrics"].get(
                        "q1_tree_branch_overlay_conflicting_hits", 0
                    ) for row in group
                ),
                "branch_overlay_early_commit_hits": sum(
                    row["metrics"].get(
                        "q1_tree_branch_overlay_early_commit_hits", 0
                    ) for row in group
                ),
                "branch_overlay_early_commit_lead_cycles": sum(
                    row["metrics"].get(
                        "q1_tree_branch_overlay_early_commit_lead_cycles", 0
                    ) for row in group
                ),
                "context_cache_rows": max(
                    (row["metrics"].get("q1_tree_context_cache_rows", 0)
                     for row in group),
                    default=0,
                ),
                "candidate_nodes_by_source": {
                    source: sum(
                        row["metrics"].get(
                            f"q1_tree_candidate_nodes_{source}", 0
                        )
                        for row in group
                    )
                    for source in ("history", "context_cache", "branch_overlay")
                },
                "accepted_nodes_by_source": {
                    source: sum(
                        row["metrics"].get(
                            f"q1_tree_accepted_nodes_{source}", 0
                        )
                        for row in group
                    )
                    for source in ("history", "context_cache", "branch_overlay")
                },
                "skipped_no_history": sum(row["metrics"].get("q1_tree_skipped_no_history", 0) for row in group),
                "exact_text_matches_native": sum(
                    row["text_sha256"] == native[
                        (row["round"], row["prompt_id"], row["length"])
                    ]["text_sha256"] for row in group
                ) if native else None,
                "exact_output_id_matches_native": (
                    sum(
                        row.get("output_ids") == native[
                            (row["round"], row["prompt_id"], row["length"])
                        ].get("output_ids")
                        for row in group
                    )
                    if native and all(row.get("output_ids") is not None for row in group)
                    else None
                ),
                "output_id_first_mismatches_native": parity_details,
            }
        summary[mode] = by_length
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
