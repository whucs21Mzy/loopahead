"""Quality-screened follow-up to long tasks that degenerated at cap 1024.

The old results stay intact. This new suite starts with ordinary and K-optimized
LoopSpec only, cap 768 and normal EOS. Long output is not guaranteed: coherent
natural completions are preferable to filler or a forced length. Fusion/tile
arms can be selected only after reviewing the baseline outputs.
"""
from __future__ import annotations

import sys

from benchmark_joint_core_long import arms, make_manifests as render_manifests
from benchmark_joint_core_long import summarize as previous_summary
from benchmark_q1_tail_sources import main as run_matched


CASES = (
    {
        "name": "eggs_and_bakery", "suite": "arithmetic", "expected": [18, 12],
        "quality_screen": "two independent simple problems; first adapted from the previous natural-EOS egg task",
        "question": (
            "Solve these two independent arithmetic problems in the order given. "
            "For each, use a short paragraph to explain the calculation and check the answer another way. "
            "First: Janet's ducks lay 16 eggs a day. She eats 3 eggs and uses 4 eggs for baking. "
            "She sells all remaining eggs for $2 each. How many dollars does she earn that day? "
            "Second: A bakery makes 8 trays of 6 rolls each. It sells 30 rolls and donates 6 rolls. "
            "How many rolls remain? The problems are unrelated. Do not use a table or add more problems. "
            "After the two explanations, end with 'Final answer: <first answer>, <second answer>' "
            "using two integers."
        ),
    },
    {
        "name": "savings_and_bus_groups", "suite": "arithmetic", "expected": [45, 7],
        "quality_screen": "two independent integer word problems, no compound optimization or percentage audit",
        "question": (
            "Solve the following two independent word problems. Give a short explanation and one check "
            "for the first problem, then do the same for the second, and stop after the final answers. "
            "First: Mira starts with no money. She saves $12 each week for 5 weeks and then receives "
            "a $20 gift. She buys a bag for $35. How many dollars does she have left? "
            "Second: Four buses each bring 12 students to a museum. There are also 8 teachers. "
            "All students and teachers are divided equally into 8 groups. How many people are in each group? "
            "Use ordinary paragraphs, not a table or a long list. End with "
            "'Final answer: <first answer>, <second answer>' using two integers."
        ),
    },
    {
        "name": "dedup_and_counts", "suite": "mixed", "expected": None,
        "quality_screen": "extends the previous natural-EOS dedup task with one distinct small function",
        "question": (
            "Write two short Python functions for lists of strings, using only the standard library. "
            "The first removes duplicates while preserving the order of first appearance. The second "
            "returns a dictionary mapping each distinct string to its occurrence count. "
            "Show one example using ['red', 'blue', 'red', 'green', 'blue'] for both functions, with exact "
            "expected outputs. Explain briefly why the first function preserves order, why the second "
            "counts duplicates, their time and memory costs, and what each returns for an empty list. "
            "Give the code and a few short explanatory paragraphs. Do not write a numbered tutorial, "
            "a table, or a long test suite; finish after the explanation."
        ),
    },
    {
        "name": "cache_plain_explanation", "suite": "mixed", "expected": None,
        "quality_screen": "bounded prose explanation, no numerical schedule, table, or open-ended enumeration",
        "question": (
            "Explain caching to a beginner in at most 300 words of ordinary prose. Use a librarian "
            "keeping frequently requested books on a small desk as the analogy. Explain a cache hit, "
            "a cache miss, why capacity is limited, and why old information sometimes needs to be refreshed. "
            "Include a concrete example with a desk that holds two books and requests for A, B, A, C; "
            "assume the least recently used book is removed when the desk is full. Explain which book "
            "is removed and why. Finish by explaining why caching cannot speed up every workload. "
            "Use three or four paragraphs, without headings, tables, bullet points, or additional examples."
        ),
    },
)


def make_manifests(root, **kwargs):
    render_manifests(root, cases=CASES, **kwargs)


def summarize(status, records, reference, *, cap):
    report = previous_summary(status, records, reference, cap=cap)
    report["notes"].extend([
        "This is a separately labeled quality-screen follow-up; earlier degenerate 1024-cap outputs are retained, not discarded.",
        "Review baseline coherence, arithmetic, repetition, and finish reasons before interpreting fusion performance.",
        "The new tasks may finish well below the cap; the output length is never forced.",
    ])
    return report


def main(argv=None, *, arm_builder=arms):
    arguments = list(sys.argv[1:] if argv is None else argv)
    run_matched(["--cap", "768", "--ids", "0,1,2,3", "--arms", "loopspec", *arguments],
        arm_builder=arm_builder, family="raven_joint_core_long_clean", report_builder=summarize,
        manifest_builder=make_manifests,
        scope="baseline quality screen after degenerate longer tasks; simple arithmetic pairs and finite prose/code; official chat and normal EOS")


if __name__ == "__main__":
    main()
