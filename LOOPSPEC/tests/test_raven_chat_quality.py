import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("raven_chat_quality", Path(__file__).parents[1]/"scripts/raven_chat_quality.py")
quality = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quality)


def test_reference_greedy_ties_choose_smallest_id_not_topk_order():
    import torch
    logits = torch.zeros(9000)
    logits[848] = logits[7038] = 19.0
    assert quality.greedy_token_id(logits) == 848


def test_intermediate_correct_number_is_not_a_correct_final_answer():
    assert quality.answer_quality("391 is a number.\nFinal answer: 451", [391])["answer_status"] == "incorrect"
    assert quality.answer_quality("We could try 391 pencils", [391])["answer_status"] == "unparsed"


def test_final_answer_pairs_and_missing_marker():
    assert quality.answer_quality("Reasoning\nFinal answer: 49, 0.", [49, 0])["answer_status"] == "correct"
    assert quality.answer_quality("Final answer: 57, 104", [49, 0])["answer_status"] == "incorrect"
    assert quality.answer_quality("Final answer: 51 pencils per bag, 9 pencils remain.", [49, 0])["answer_status"] == "incorrect"
    assert quality.answer_quality("Final answer: 49 pencils per bag, 0 pencils remain.", [49, 0])["answer_status"] == "correct"
    assert quality.answer_quality("Final answer: 391,0", [391])["answer_status"] == "unparsed"
    assert quality.answer_quality("Final answer: 2,000", [2000])["answer_status"] == "correct"
    assert quality.answer_quality("The bag holds 49 and zero remain", [49, 0])["answer_status"] == "unparsed"
    assert quality.answer_quality("100", [100])["answer_status"] == "correct"


def test_manifest_uses_exact_template_ids_without_extra_bos():
    class Tokenizer:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            assert messages[1]["role"] == "user" and add_generation_prompt
            return "<BOS><user>question<Huginn>"
        def encode(self, text, add_special_tokens):
            assert not add_special_tokens
            return [65504, 3, 7]
    rows = quality.build_manifest(Tokenizer(), [65505, 65508])
    assert len(rows) == 3
    assert all(r["input_ids"] == [65504, 3, 7] and r["eos_token_ids"] == [65505, 65508] for r in rows)
