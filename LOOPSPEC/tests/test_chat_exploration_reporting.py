import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from summarize_chat_exploration import final_quality


def test_currency_and_thousands_are_only_parsed_after_final_marker():
    assert final_quality("Intermediate: 70000.\nFinal answer: $65, 000", [70000])["answer_status"] == "incorrect"
    assert final_quality("Final answer: $18", [18])["answer_status"] == "correct"
    assert final_quality("Intermediate: 18, but I cannot answer.", [18])["answer_status"] == "unparsed"


def test_boxed_answer_is_supported_but_ambiguous_prose_is_not():
    assert final_quality(r"Answer: \boxed{18}", [18])["answer_status"] == "correct"
    assert final_quality("Final answer: <number>\nTotal meters run: 1800 meters", [540])["answer_status"] == "unparsed"
    assert final_quality("Final answer: 18 or 20", [18])["answer_status"] == "unparsed"


def test_mixed_is_not_falsely_scored():
    assert final_quality("Some code with 18", None)["answer_status"] == "not_scored"
