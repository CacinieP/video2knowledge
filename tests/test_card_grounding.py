"""Card diagnostics: grounding numbers/bigrams, and explicit arithmetic.

The arithmetic probe is the only part of "is this card correct" that can be decided
mechanically, so its failure modes matter more than its coverage: a parser that
reports false positives here is worse than no probe at all. Both of the first two
cases below were false positives I shipped and then found on real data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import card_grounding as cg  # noqa: E402


@pytest.mark.parametrize("text", [
    "3×3×3 = 27",
    "4×24 = 96",
    "72×2＝144",
    "1,000+2,000=3,000",
    "1+1+4=6，1+1+4+9=15",      # two claims separated by a full-width comma
])
def test_correct_arithmetic_is_not_flagged(text):
    assert cg.check_arithmetic(text) == []


def test_a_wrong_claim_is_flagged():
    bad = cg.check_arithmetic("2+2=5")
    assert len(bad) == 1 and bad[0][0] == "2+2 = 5"
    assert bad[0][1] == 5.0 and bad[0][2] == 4.0


def test_a_variable_is_not_read_as_a_times_sign():
    # "1+x+x²" is a formula, not arithmetic; it must not be evaluated at all.
    assert cg.check_arithmetic("母函数 G(x)=1+x+x²") == []


def test_two_claims_on_one_line_are_split_at_the_comma():
    """"1+1+4=6，1+1+4+9=15" — reading the comma as a thousands separator gave
    61 and flagged a correct card. Only ,ddd is a separator."""
    assert cg.check_arithmetic("1+1+4=6，1+1+4+9=15") == []
    assert cg.check_arithmetic("1,000+1=1,001") == []


def test_numbers_need_two_digits_to_count_as_grounding_evidence():
    assert cg.norm_numbers("有 5 种，共 512 种") == {"512"}


def test_bigrams_drop_filler():
    grams = cg.bigrams("这个函数就是母函数")
    assert "函数" in grams and "我们" not in grams


def test_the_report_is_written_and_the_tool_always_exits_zero(tmp_path, monkeypatch):
    d = tmp_path / "chap/1_1_ep"
    d.mkdir(parents=True)
    (d / "subtitles.json").write_text(json.dumps(
        {"segments": [{"start": 0, "end": 1, "text": "三个三相乘等于二十七"}]}),
        encoding="utf-8")
    (d / "cards.csv").write_text(
        "question,answer\n三乘三乘三等于多少？,3×3×3 = 27\n"
        "两个二相加？,2+2=5\n", encoding="utf-8")
    report = tmp_path / "r.json"
    monkeypatch.setattr(sys, "argv", ["card_grounding.py", str(tmp_path), str(report)])
    assert cg.main() == 0
    rows = json.loads(report.read_text(encoding="utf-8"))
    assert len(rows) == 2
    flagged = [r for r in rows if r["bad_arithmetic"]]
    assert len(flagged) == 1 and "2+2" in flagged[0]["bad_arithmetic"][0][0]
