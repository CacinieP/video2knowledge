"""Synthetic, model-free safeguards for the board discrepancies in #38."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from math_evidence import audit_math  # noqa: E402


def audit(asr="", board="", notes="", rows=()):
    return audit_math([{"start": 0, "text": asr}], [{"start": 12.5, "text": board}], notes, rows)


def test_three_disagreeing_sources_only_hold_the_affected_question():
    result = audit("3u = -9", "结果：u=3", "- [00:12] u=3",
                   [["求 u？", "u = 4"], ["斜率如何定义？", "变化量之比"]])
    assert result["blocked_rows"] == [0]
    conflict, = result["conflicts"]
    assert conflict["target"] == "u" and conflict["values"] == ["-3", "3", "4"]
    assert conflict["frame_times"] == [12.5]
    assert result["evidence"][0]["text"] == "3u=-9"
    assert result["evidence"][0]["role"] == "stem"


def test_sign_disagreement_with_a_natural_language_answer():
    hit = audit(board="题目：7 求 k=____。\n结果：k=5",
                notes="讲解：k=−5\n画面：k=5", rows=[["如何求k的值？", "k等于6。"]])
    assert hit["conflicts"][0]["values"] == ["-5", "5", "6"]
    assert hit["blocked_rows"] == [0]


@pytest.mark.parametrize("answer", ["−3", "u = -3.0", "u=-6/2", r"$u=\frac{-9}{3}$"])
def test_correct_and_equivalent_answers_are_kept(answer):
    result = audit("3u=-9", "推导：u=−3", rows=[["求 u？", answer]])
    assert not result["conflicts"]
    assert result["evidence"][-1]["value"] == "-3"


def test_question_and_condition_boundaries():
    result = audit(board="第1题：若 t>0，则u=1；当t<0时，u=-1。\n第2题：u=3",
                   rows=[["第1题，当t<0时求u", "u=-1"], ["第2题求u", "u=3"],
                         ["第1题，若t>0，则u为何值？", "u=-1"]])
    assert result["blocked_rows"] == [2]
    conflict, = result["conflicts"]
    assert (conflict["question"], conflict["condition"]) == ("1", "t>0")


def test_next_question_and_unscoped_ambiguous_claims_are_not_folded_in():
    assert not audit("3u=-9", "u=-3\n下一题：u=7", rows=[["求u", "-3"]])["conflicts"]
    assert not audit(board="例1：u=7\n例2：u=-4", rows=[["求u", "-3"]])["conflicts"]


@pytest.mark.parametrize("before,after", [
    ("x₁", "x₂"), ("x²", "x³"), ("x_1", "x^1"), (r"P(\bar B)", "P(B)"),
    ("AB", "BA"), ("B^*A^*", "A^*B^*"), ("-x", "x"),
])
def test_structural_changes_survive_normalization(before, after):
    assert audit(board=f"R={before}", rows=[["求 R", f"R={after}"]])["blocked_rows"] == [0]


@pytest.mark.parametrize("before,after", [
    ("x₁", "x_{1}"), ("x²", "x^{2}"), (r"P(\overline{B})", "P(B̅)"),
    ("B^* A^*", "B*A*"), ("x", "x"), ("A+B", "B+A"),
])
def test_equivalent_typography_or_unknown_equivalence_does_not_trigger(before, after):
    assert not audit(board=f"R={before}", rows=[["求 R", f"R={after}"]])["conflicts"]


def test_a_checked_answer_is_not_in_conflict_with_a_rejected_distractor():
    board = "(A) u=-1 ✗\n(B) u=1 ✓\n~~u=-1~~"
    correct = audit(board=board, notes="选项A：u=-1\n答案为B",
                    rows=[["应该选谁", "B"], ["求u？", "u=1"]])
    assert not correct["conflicts"]
    assert {e["role"] for e in correct["evidence"]} >= {"option", "check", "cross"}
    result = audit(board=board, rows=[["应选哪一项", "选A"], ["求u？", "u=1"]])
    assert result["blocked_rows"] == [0]
    assert result["conflicts"][0]["reason"] == "choice"


def test_standalone_ocr_marks_and_inverted_matrix_rules():
    result = audit("矩阵可交换时公式成立，不交换就不能用。",
                   "(A) R=AB\n(B) R=BA\nRed X next to (A), checkmark on (B).",
                   "画面：R=AB\n若交换则公式失效",
                   [["在何种条件下成立？", "无法交换的情况下会起作用。"], ["正确选项？", "B"]])
    assert result["blocked_rows"] == [0]
    reasons = {(c["condition"], c["reason"]) for c in result["conflicts"]}
    assert reasons == {("", "rejected_option"), ("AB=BA", "condition"), ("AB≠BA", "condition")}


def test_repeated_distractor_does_not_override_the_checked_formula():
    board = "(A) u=-1 ✗ (B) u=1 ✓"
    good = audit(board=board, notes="结论：u=-1", rows=[["求u", "u=1"]])
    assert [c["reason"] for c in good["conflicts"]] == ["rejected_option"]
    assert good["blocked_rows"] == []
    wrong = audit(board=board, notes="结论：u=-1", rows=[["求u", "u=4"]])
    assert wrong["blocked_rows"] == [0]
    claim, = [c for c in wrong["conflicts"] if c["reason"] == "equation"]
    assert claim["values"] == ["1", "4"] and claim["frame_times"] == [12.5]


def test_qa_copy_is_not_an_independent_source_and_prose_is_not_math():
    assert not audit(asr="数据交换能用，详见 https://example.org/?x=7", board="3u+u=12",
                     notes="- [01:01] 若交换则公式失效\nQ: 求u？\nA: u=3",
                     rows=[["求u？", "u=4"], ["求x？", "x=9"]])["conflicts"]


def test_checked_formula_and_matrix_order():
    hit = audit(board="(A) R=AB\n(B) R=BA ✓", rows=[["求R", "R=AB"]])
    assert hit["blocked_rows"] == [0]
    assert not audit(board="若AB=BA，则R=AB", rows=[["若AB=BA，则R是什么？", "R=BA"]])["conflicts"]


def test_horizontal_choices_and_numeric_noise():
    result = audit(board="(A) u=2 ✗ (B) u=3 ✓", rows=[["求u", "3"]])
    assert not result["conflicts"]
    assert audit(board="k=1,000", rows=[["求k", "1000"]])["blocked_rows"] == []


def test_multiclause_rendered_answers_are_not_evidence_against_other_rows():
    rows = [["第1题求u？", "第1题 u=3。即u=3。"], ["第1题求u？", "u=2"]]
    rendered = "\n".join(f"Q: {q}\nA: {a}" for q, a in rows)
    result = audit(notes=rendered, rows=rows)
    assert {e["source"] for e in result["evidence"]} == {"qa"}
    assert not result["conflicts"]
    assert not audit(board="x=13:00", rows=[["求 x?", "x=17"]])["conflicts"]


@pytest.mark.parametrize("choice", ["(A)", "A.", "（A）"])
def test_qa_choice_is_not_just_a_displayed_option(choice):
    assert audit(board="(A) u=2 ✗ (B) u=3 ✓", rows=[["选择哪项？", choice]])["blocked_rows"] == [0]


def test_preserve_spaced_signs_and_trailing_explanations():
    assert not audit(board="u=-3（负数）", rows=[["求u？", "- 3"]])["conflicts"]
    assert audit(board="u=3", rows=[["求u？", "- 3"]])["blocked_rows"] == [0]


def test_two_cases_or_exercises_on_the_same_line():
    assert not audit(board="例1 u=1，例2 u=2", rows=[["例1 求u", "u=1"]])["conflicts"]
    assert not audit(board="若t>0，则u=1，若t<0，则u=-1", rows=[["若t>0，求u", "u=1"]])["conflicts"]
