"""Small answer-quality smoke set; independent of model/serving implementations."""
import re

CASES = (
    {"name": "multiply", "question": "Calculate 17 * 23. Show brief reasoning, then end with 'Final answer: <number>'.",
     "expected": [391]},
    {"name": "shop", "question": "A shop has 17 boxes with 23 pencils each. It gives away 48 pencils, then packs the rest equally into 7 bags. How many pencils are in each full bag, and how many remain? Show brief reasoning, then end with 'Final answer: <pencils per bag>, <remainder>'.",
     "expected": [49, 0]},
    {"name": "sum", "question": "Calculate 42 + 58. Show brief reasoning, then end with 'Final answer: <number>'.",
     "expected": [100]},
)


def greedy_token_id(logits):
    """HF greedy tie rule, independent of top-k diagnostic ordering."""
    return int(logits.argmax())


def build_manifest(tokenizer, eos_ids):
    rows = []
    for index, case in enumerate(CASES):
        messages = [{"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": case["question"]}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # The template includes BOS: never tokenize this string with an extra BOS.
        ids = tokenizer.encode(text, add_special_tokens=False)
        rows.append({**case, "prompt_id": index, "text": text, "input_ids": ids,
                     "eos_token_ids": list(eos_ids), "messages": messages})
    return rows


def answer_quality(text, expected):
    """Conservative final-answer parser, NOT a GSM8K accuracy metric.

    Intermediate numbers never count as a correct answer. Missing/ambiguous
    markers remain unparsed and require manual review of the retained output.
    """
    markers = list(re.finditer(r"final\s+answer\s*:\s*([^\n]*)", text, re.I))
    suffix = markers[-1].group(1) if markers else text.strip()
    suffix = suffix.replace("**", "").strip().rstrip(".")
    parsed = None
    if len(expected) == 2 and markers:
        # Only these explicit answer units; no fishing intermediate numbers
        # out of arbitrary reasoning text or explanations after the marker.
        pair = re.fullmatch(r"(-?\d+)(?:\s+pencils?\s+per\s+bag)?\s*,\s*"
                            r"(-?\d+)(?:\s+pencils?\s+remain)?", suffix, re.I)
        parsed = [int(x) for x in pair.groups()] if pair else None
    elif len(expected) == 1:
        match = re.fullmatch(r"-?(?:\d+|\d{1,3}(?:,\d{3})+)", suffix)
        parsed = [int(suffix.replace(",", ""))] if match else None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return {"expected": expected, "parsed_final_answer": parsed,
            "answer_status": "unparsed" if parsed is None else "correct" if parsed == expected else "incorrect",
            "nonempty_lines": len(lines), "duplicate_lines": len(lines) - len(set(lines))}
