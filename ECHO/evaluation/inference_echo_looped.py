"""Command-line smoke runner for standalone Ouro + ECHO decoding."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid

import torch
from transformers import AutoTokenizer

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from echo.automaton import Automaton
from echo.inference.looped_echo import (
    LoopedEchoGenerator,
    LoopedEchoResult,
    LoopedEchoStats,
    _first_stop_index,
)
from echo.model.looped_ouro import (
    OuroLoopedEchoBackend,
    SplitOuroLoopedEchoBackend,
)


def parse_dtype(name: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return mapping[name]


class OuroGreedyGenerator:
    """Greedy AR baseline over the same explicit Ouro backend and cache."""

    def __init__(self, backend, tokenizer):
        self.backend = backend
        self.tokenizer = tokenizer

    @torch.inference_mode()
    def generate(
        self,
        input_ids,
        *,
        max_new_tokens,
        stop_token_sequences=(),
        **_unused,
    ):
        input_ids = input_ids.to(self.backend.device)
        prompt_length = input_ids.shape[1]
        if self.backend.device.type == "cuda":
            torch.cuda.synchronize(self.backend.device)
        prefill_started = time.perf_counter()
        cache, output = self.backend.prefill(input_ids)
        if self.backend.device.type == "cuda":
            torch.cuda.synchronize(self.backend.device)
        prefill_seconds = time.perf_counter() - prefill_started

        committed = input_ids.clone()
        logits = output.logits[:, -1:, :]
        if self.backend.device.type == "cuda":
            torch.cuda.synchronize(self.backend.device)
        decode_started = time.perf_counter()
        for _ in range(max_new_tokens):
            token = logits[:, -1, :].argmax(dim=-1)
            output = self.backend.forward_token_ids(token, committed.shape[1], cache)
            committed = torch.cat((committed, token[:, None]), dim=1)
            logits = output.logits[:, -1:, :]
            stop_index = _first_stop_index(
                committed, prompt_length, stop_token_sequences
            )
            if stop_index is not None:
                committed = committed[:, : prompt_length + stop_index]
                break
            if (
                self.tokenizer.eos_token_id is not None
                and int(token.item()) == self.tokenizer.eos_token_id
            ):
                break
        if self.backend.device.type == "cuda":
            torch.cuda.synchronize(self.backend.device)
        decode_seconds = time.perf_counter() - decode_started
        completion_tokens = committed.shape[1] - prompt_length
        stats = LoopedEchoStats(
            outer_steps=completion_tokens,
            target_accepted=completion_tokens,
            target_accept_lengths=[1] * completion_tokens,
            stage_timings={
                "prefill_seconds": prefill_seconds,
                "decode_seconds": decode_seconds,
                "stage_total_seconds": prefill_seconds + decode_seconds,
            },
        )
        return LoopedEchoResult(sequences=committed, stats=stats)


def generate_once(generator, tokenizer, prompt: str, args):
    inputs = tokenizer(prompt, return_tensors="pt").input_ids
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    started = time.perf_counter()
    result = generator.generate(
        inputs,
        max_new_tokens=args.max_new_tokens,
        verification_threshold=args.verification_threshold,
        max_num_draft=args.max_num_draft,
        min_num_draft=args.min_num_draft,
        max_breadth=args.max_breadth,
        ngram=args.ngram,
        stop_token_sequences=args.stop_token_sequences,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    completion = result.sequences[0, inputs.shape[1] :]
    text = tokenizer.decode(completion, skip_special_tokens=True).strip()
    return text, result, elapsed, int(completion.numel())


def run_jsonl_benchmark(generator, tokenizer, args) -> None:
    question_file = args.question_file or f"data/{args.bench_name}/question.jsonl"
    answer_file = args.answer_file or (
        f"data/{args.bench_name}/model_answer/"
        f"{args.model_id}-looped-echo-S{args.shallow_steps}-T{args.verification_threshold}.jsonl"
    )
    with open(question_file, encoding="utf-8") as source:
        questions = [json.loads(line) for line in source if line.strip()]
    questions = questions[args.question_begin : args.question_end]
    answer_dir = os.path.dirname(answer_file)
    if answer_dir:
        os.makedirs(answer_dir, exist_ok=True)
    totals = {
        "questions": 0,
        "completion_tokens": 0,
        "outer_steps": 0,
        "draft_trees": 0,
        "drafted_nodes": 0,
        "shallow_accepted": 0,
        "target_accepted": 0,
        "corrections": 0,
        "wall_seconds": 0.0,
        "draft_seconds": 0.0,
        "transfer_seconds": 0.0,
        "target_seconds": 0.0,
        "stage_total_seconds": 0.0,
        "prefill_seconds": 0.0,
        "decode_seconds": 0.0,
        "draft_calls": 0,
        "target_calls": 0,
        "transferred_bytes": 0,
    }
    all_accept_lengths = []
    with open(answer_file, "w", encoding="utf-8") as sink:
        for index, question in enumerate(questions, start=1):
            turns = []
            steps = []
            new_tokens = []
            wall_time = []
            accept_lengths = []
            turn_stage_timings = []
            for prompt in question["turns"]:
                text, result, elapsed, token_count = generate_once(
                    generator, tokenizer, prompt, args
                )
                turns.append(text)
                steps.append(result.stats.outer_steps)
                new_tokens.append(token_count)
                wall_time.append(elapsed)
                accept_lengths.extend(result.stats.target_accept_lengths)
                turn_stage_timings.append(result.stats.stage_timings)
                totals["completion_tokens"] += token_count
                totals["outer_steps"] += result.stats.outer_steps
                totals["draft_trees"] += result.stats.draft_trees
                totals["drafted_nodes"] += result.stats.drafted_nodes
                totals["shallow_accepted"] += result.stats.shallow_accepted
                totals["target_accepted"] += result.stats.target_accepted
                totals["corrections"] += result.stats.corrections
                totals["wall_seconds"] += elapsed
                for key, value in result.stats.stage_timings.items():
                    if key in totals:
                        totals[key] += value
            totals["questions"] += 1
            all_accept_lengths.extend(accept_lengths)
            row = {
                "question_id": question["question_id"],
                "category": question.get("category", args.bench_name),
                "answer_id": uuid.uuid4().hex[:22],
                "model_id": args.model_id,
                "choices": [
                    {
                        "index": 0,
                        "turns": turns,
                        "decoding_steps": steps,
                        "new_tokens": new_tokens,
                        "wall_time": wall_time,
                        "accept_lengths": accept_lengths,
                        "stage_timings": turn_stage_timings,
                    }
                ],
                "tstamp": time.time(),
            }
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            print(
                f"[{index}/{len(questions)}] id={question['question_id']} "
                f"new_tokens={sum(new_tokens)} time={sum(wall_time):.2f}s"
            )
    summary = dict(totals)
    wall_seconds = float(totals["wall_seconds"])
    stage_seconds = float(totals["stage_total_seconds"])
    summary["tokens_per_second"] = (
        totals["completion_tokens"] / wall_seconds if wall_seconds else 0.0
    )
    summary["stage_tokens_per_second"] = (
        totals["completion_tokens"] / stage_seconds if stage_seconds else 0.0
    )
    summary["mean_target_accept"] = (
        sum(all_accept_lengths) / len(all_accept_lengths)
        if all_accept_lengths
        else 0.0
    )
    summary["answer_file"] = os.path.abspath(answer_file)
    summary_file = answer_file + ".summary.json"
    with open(summary_file, "w", encoding="utf-8") as sink:
        json.dump(summary, sink, ensure_ascii=False, indent=2)
        sink.write("\n")
    print(f"answers: {answer_file}")
    print(f"summary: {summary_file}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--mode", choices=("echo", "ar"), default="echo")
    parser.add_argument("--prompt", default="Solve: 17 * 23 =")
    parser.add_argument("--bench-name", choices=("gsm8k", "mgsm"))
    parser.add_argument("--question-file")
    parser.add_argument("--question-begin", type=int, default=0)
    parser.add_argument("--question-end", type=int)
    parser.add_argument("--answer-file")
    parser.add_argument("--model-id", default="ouro-1.4b")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--shallow-steps", type=int, default=2)
    parser.add_argument("--verification-threshold", type=int, default=5)
    parser.add_argument("--max-num-draft", type=int, default=64)
    parser.add_argument(
        "--min-num-draft", type=int,
        help="enable adaptive tree budget; shrink to this size after two fully accepted target blocks",
    )
    parser.add_argument("--max-breadth", type=int, default=8)
    parser.add_argument("--ngram", type=int, default=10)
    parser.add_argument("--max-nodes", type=int, default=30000)
    parser.add_argument(
        "--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16"
    )
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--draft-device")
    parser.add_argument("--target-device")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument(
        "--stop",
        action="append",
        help="stop string; repeat for multiple strings (GSM8K defaults to a new Q:)",
    )
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    stop_strings = args.stop
    if stop_strings is None and args.bench_name in ("gsm8k", "mgsm"):
        stop_strings = ["\n\nQ:", "<|im_end|>"]
    args.stop_token_sequences = [
        tokenizer.encode(value, add_special_tokens=False)
        for value in (stop_strings or [])
    ]
    if bool(args.draft_device) != bool(args.target_device):
        parser.error("--draft-device and --target-device must be provided together")
    if args.mode == "ar" and args.draft_device:
        parser.error("--draft-device/--target-device are only valid in echo mode")
    if args.mode == "ar":
        backend = OuroLoopedEchoBackend.from_pretrained(
            args.model_path,
            shallow_steps=args.shallow_steps,
            torch_dtype=parse_dtype(args.dtype),
            device_map=args.device_map,
            attn_implementation=args.attn_implementation,
        )
        generator = OuroGreedyGenerator(backend, tokenizer)
    elif args.draft_device:
        backend = SplitOuroLoopedEchoBackend.from_pretrained(
            args.model_path,
            draft_device=args.draft_device,
            target_device=args.target_device,
            shallow_steps=args.shallow_steps,
            torch_dtype=parse_dtype(args.dtype),
            attn_implementation=args.attn_implementation,
        )
        automaton = Automaton(args.max_nodes)
        automaton.init_logits(backend.vocab_size, args.max_breadth)
        generator = LoopedEchoGenerator(backend, tokenizer, automaton)
    else:
        backend = OuroLoopedEchoBackend.from_pretrained(
            args.model_path,
            shallow_steps=args.shallow_steps,
            torch_dtype=parse_dtype(args.dtype),
            device_map=args.device_map,
            attn_implementation=args.attn_implementation,
        )
        automaton = Automaton(args.max_nodes)
        automaton.init_logits(backend.vocab_size, args.max_breadth)
        generator = LoopedEchoGenerator(backend, tokenizer, automaton)

    if args.bench_name:
        run_jsonl_benchmark(generator, tokenizer, args)
        return

    text, result, elapsed, token_count = generate_once(
        generator, tokenizer, args.prompt, args
    )
    print(tokenizer.decode(result.sequences[0], skip_special_tokens=True))
    print(
        "\n[looped-echo] "
        f"new_tokens={token_count} "
        f"time={elapsed:.3f}s "
        f"outer_steps={result.stats.outer_steps} "
        f"draft_trees={result.stats.draft_trees} "
        f"drafted_nodes={result.stats.drafted_nodes} "
        f"shallow_accepted={result.stats.shallow_accepted} "
        f"target_accepted={result.stats.target_accepted} "
        f"corrections={result.stats.corrections} "
        f"mean_target_accept={result.stats.mean_target_accept:.2f}"
    )
    if result.stats.stage_timings:
        print("[looped-echo stages]", result.stats.stage_timings)


if __name__ == "__main__":
    main()
