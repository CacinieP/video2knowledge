"""Exercise the board discrepancy across old corpora, new exports, and a rebuild."""
import csv
import json
import sqlite3
import sys
import zipfile
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_knowledge as bk
import card_grounding as cg
import gen_apkg
import merge_visual
import verify_corpus as vc


def _lesson(root, answer="3"):
    d = root / "chapter" / "lesson"
    frames = d / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    (frames / "suspect_001.jpg").touch()
    (frames / "frames.json").write_text('{"duration":20,"frames":[]}')
    (d / "subtitles.json").write_text(json.dumps({
        "duration": 16, "segments": [{"start": 0, "end": 16, "text": "3u=-9"}]}))
    (d / "captions.json").write_text(json.dumps([
        {"start": 0, "end": 18, "text": "3u = -9"},
        {"start": 18, "end": 20, "text": f"u = {answer}", "frame_file": "frames/suspect_001.jpg"}]))
    return d


def _gate(root, monkeypatch, expected):
    report = root / "report.json"
    monkeypatch.setattr(sys, "argv", ["verify_corpus.py", str(root), str(report)])
    assert vc.main() == expected
    return json.loads(report.read_text(encoding="utf-8"))


def test_issue_38_legacy_artifacts_have_three_independent_failures(tmp_path, monkeypatch):
    d = _lesson(tmp_path)
    caps = d / "captions.json"
    data = json.loads(caps.read_text())
    data[-1]["end"] = 2
    caps.write_text(json.dumps(data))
    (d / "knowledge.md").write_text("## 时间轴\n- [00:35] u = 3\n\nQ: 求 u？\nA: u = 4\n")
    cards = d / "cards.csv"
    cards.write_text("question,answer\n求 u？,u = 4\n")
    result = _gate(tmp_path, monkeypatch, 1)
    assert {k for k, v in result["fails"].items() if v} == {
        "caption_interval", "knowledge_timestamp", "math_conflict"}
    assert result["math_conflicts"]["chapter/lesson"]["card_rows"] == [1]
    report = tmp_path / "cards.json"
    monkeypatch.setattr(sys, "argv", ["card_grounding.py", str(tmp_path), str(report)])
    assert cg.main() == 0
    card, = json.loads(report.read_text(encoding="utf-8"))
    assert card["math_conflicts"][0]["values"] == ["-3", "3", "4"]
    assert not card["bad_arithmetic"] and not card["ungrounded_numbers"]
    cards.unlink()
    assert _gate(tmp_path, monkeypatch, 1)["fails"]["math_conflict"]


def test_only_disputed_qa_is_withheld_and_clean_rebuild_releases_it(tmp_path, monkeypatch):
    def build(ocr, answer):
        d = _lesson(tmp_path, ocr)
        subs, merged = d / "subtitles.json", d / "merged.json"
        monkeypatch.setattr(sys, "argv", ["merge_visual.py", "--subtitles", str(subs),
                            "--visual", str(d / "captions.json"), "--out", str(merged)])
        assert merge_visual.main() == 0
        analysis = {"summary": "代数练习", "timeline": "[00:03] 计算", "key_points": "代数",
                    "glossary": "", "bullets": "", "qa": f"Q: 求 u？\nA: {answer}\nQ: 单位元？\nA: 乘法为一"}
        monkeypatch.setattr(bk, "build_analysis", lambda *a, **k: analysis)
        monkeypatch.setattr(bk, "build_visual_timeline", lambda *a, **k: "")
        for fmt in ("html", "csv"):
            monkeypatch.setattr(sys, "argv", ["build_knowledge.py", "--subtitles", str(subs),
                                "--merged", str(merged), "--out-dir", str(d), "--format", fmt])
            assert bk.main() == 0
        with (d / "cards.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        return d, rows

    d, cards = build("3", "u=4")
    assert [r["question"] for r in cards] == ["单位元？"]
    review = json.loads((d / "math_review.json").read_text(encoding="utf-8"))
    assert review["blocked_cards"] == [{"question": "求 u？", "answer": "u=4"}]
    md = (d / "knowledge.md").read_text(encoding="utf-8")
    assert "时长: 00:20" in md
    assert "公式与答案待核验" in md and "A: u=4" not in md
    assert "[00:18] [原帧](frames/suspect_001.jpg)" in md.split("## 摘要")[0]
    assert 'href="frames/suspect_001.jpg"' in (d / "knowledge.html").read_text(encoding="utf-8")
    assert _gate(tmp_path, monkeypatch, 1)["fails"]["math_conflict"]
    # Even if the old CSV is restored in a different order, a knowledge-only
    # build has left enough information to suppress the exact disputed pair.
    with (d / "cards.csv").open("a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow(["求 u？", "u=4", "", "", "old"])
    deck = d / "cards.apkg"
    monkeypatch.setattr(sys, "argv", ["gen_apkg.py", "--csv", str(d / "cards.csv"), "--out", str(deck)])
    assert gen_apkg.main() == 0
    with zipfile.ZipFile(deck) as z:
        db = tmp_path / "deck.db"
        db.write_bytes(z.read("collection.anki2"))
    with closing(sqlite3.connect(db)) as con:
        fields, = con.execute("SELECT flds FROM notes").fetchall()
        assert fields[0].split("\x1f")[0] == "单位元？"

    d, cards = build("-3", "u=-6/2")
    assert [r["question"] for r in cards] == ["求 u？", "单位元？"]
    assert not json.loads((d / "math_review.json").read_text(encoding="utf-8"))["conflicts"]
    assert not _gate(tmp_path, monkeypatch, 0)["math_conflicts"]


def test_legacy_markdown_qa_is_checked_without_a_csv(tmp_path, monkeypatch):
    d = _lesson(tmp_path, "-3")
    (d / "knowledge.md").write_text("- Q：求u？\n  A：u=4\n", encoding="utf-8")
    result = _gate(tmp_path, monkeypatch, 1)
    assert result["fails"]["math_conflict"] == ["chapter/lesson"]
    assert not result["math_conflicts"]["chapter/lesson"]["card_rows"]


def test_csv_only_review_cannot_hide_behind_an_old_document(tmp_path, monkeypatch):
    d = _lesson(tmp_path, "-3")
    (d / "knowledge.md").write_text("old document")
    (d / "math_review.json").write_text('{"conflicts":[{"target":"u","values":["-3","4"]}]}')
    data = _gate(tmp_path, monkeypatch, 1)
    assert data["fails"]["math_conflict"] == ["chapter/lesson"]
