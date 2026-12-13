"""The acceptance gate must fail on the defects it claims to catch.

A gate that only ever prints PASS is worse than no gate: it converts "nobody
looked" into "verified". These tests build tiny corpora that contain exactly one
defect each and assert the gate rejects them.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import verify_corpus as vc  # noqa: E402


def _episode(root: Path, name: str, *, knowledge: str = "## 要点速览\n- 一条要点\n",
             notes: str = "## [00:01] 标题\n\n**画面**：板书\n",
             caps=None, cards: str = "question,answer\n母函数是什么？,计数工具\n"):
    d = root / name
    d.mkdir(parents=True)
    (d / "subtitles.json").write_text(json.dumps(
        {"segments": [{"start": 0, "end": 1, "text": "x"}]}), encoding="utf-8")
    (d / "knowledge.md").write_text(knowledge, encoding="utf-8")
    (d / "notes.md").write_text(notes, encoding="utf-8")
    (d / "cards.csv").write_text(cards, encoding="utf-8")
    (d / "notes.html").write_text("<p/>", encoding="utf-8")
    (d / "cards.apkg").write_text("x", encoding="utf-8")
    (d / ".done").write_text("ok", encoding="utf-8")
    if caps is not None:
        (d / "captions.json").write_text(json.dumps(
            [{"start": 0, "end": 1, "text": caps}]), encoding="utf-8")
    return d


def _run(monkeypatch, root: Path, extra: list[str] | None = None) -> int:
    argv = ["verify_corpus.py", str(root)] + (extra or [])
    monkeypatch.setattr(sys, "argv", argv)
    return vc.main()


def test_a_clean_corpus_passes(tmp_path, monkeypatch, capsys):
    _episode(tmp_path, "chap/1_1_ep")
    assert _run(monkeypatch, tmp_path) == 0
    assert "结论: PASS" in capsys.readouterr().out


@pytest.mark.parametrize("field,value", [
    ("notes", "## [00:01] 小标题：母函数定义\n"),      # label echoed as heading
    ("notes", "**画面**：乐谱上有音名与和弦\n"),        # domain word leaked
    ("notes", "**画面**：演示的器材或操作步骤\n"),      # prompt menu transcribed
    ("knowledge", "## 要点速览\n- **可靠性** 合理估计不等于不准确 [01:07]\n"),
    ("knowledge", "## 要点速览\n- 本地模型不可用\n"),   # degraded placeholder
])
def test_each_defect_fails_the_gate(tmp_path, monkeypatch, field, value):
    _episode(tmp_path, "chap/1_1_ep", **{field: value})
    assert _run(monkeypatch, tmp_path) == 1


def test_placeholder_table_row_in_captions_fails(tmp_path, monkeypatch):
    _episode(tmp_path, "chap/1_1_ep", caps="| 无文字 | 无文字 |")
    assert _run(monkeypatch, tmp_path) == 1


def test_a_restated_bullet_fails(tmp_path, monkeypatch):
    _episode(tmp_path, "chap/1_1_ep", knowledge=(
        "## 要点速览\n- **群** 群的定义 [01:00]\n- **群** 群的定义 [02:00]\n"))
    assert _run(monkeypatch, tmp_path) == 1


def test_a_spec_can_retarget_the_gate(tmp_path, monkeypatch):
    """Another course must not inherit this corpus's word list."""
    _episode(tmp_path, "chap/1_1_ep", notes="**画面**：乐谱上有音名\n")
    # default spec flags 乐谱 …
    assert _run(monkeypatch, tmp_path) == 1
    # … a spec without it does not
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"domain_leak": ["旋钮"]}), encoding="utf-8")
    assert _run(monkeypatch, tmp_path, ["--spec", str(spec)]) == 0


def test_an_unknown_spec_key_is_refused(tmp_path, monkeypatch):
    _episode(tmp_path, "chap/1_1_ep")
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"domian_leak": ["x"]}), encoding="utf-8")
    with pytest.raises(SystemExit):
        _run(monkeypatch, tmp_path, ["--spec", str(spec)])


def test_a_tool_warning_in_the_document_or_a_card_fails(tmp_path, monkeypatch):
    """merge_visual's note leaked into a shipped card:

    "求解时需要注意什么？ → 需确保讲述与画面词面重叠极低，画面归属可能错位。"
    """
    _episode(tmp_path, "chap/1_1_ep", knowledge=(
        "## 要点速览\n- 一条要点\n\n需确保讲述与画面词面重叠极低。\n"))
    assert _run(monkeypatch, tmp_path) == 1

    _episode(tmp_path / "b", "chap/1_2_ep")
    (tmp_path / "b/chap/1_2_ep/cards.csv").write_text(
        "question,answer\n要注意什么？,画面归属可能错位。\n", encoding="utf-8")
    assert _run(monkeypatch, tmp_path / "b") == 1


def test_an_empty_corpus_is_not_a_pass(tmp_path, monkeypatch, capsys):
    """0 episodes means the checks never ran; green here would be a lie."""
    assert _run(monkeypatch, tmp_path) == 1
    assert "没有找到任何一集" in capsys.readouterr().out


def test_the_report_records_what_failed(tmp_path, monkeypatch):
    _episode(tmp_path, "chap/1_1_ep", caps="| 列 | 列 |")
    report = tmp_path / "r.json"
    assert _run(monkeypatch, tmp_path, [str(report)]) == 1
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["passed"] is False
    assert data["fails"]["skeleton"] == ["chap/1_1_ep"]
