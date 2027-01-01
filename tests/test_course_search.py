"""Exercise the local search CLI against synthetic merged lessons only."""
import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

CLI = Path(__file__).resolve().parents[1] / "tools" / "course_search.py"


def run(db, command, *args, fail=False):
    result = subprocess.run([sys.executable, "-B", CLI, command, "--db", db, *args],
                            capture_output=True, encoding="utf-8", timeout=15)
    assert (result.returncode != 0) == fail, result.stderr or result.stdout
    return result.stdout


def query(db, *args):
    return [json.loads(line) for line in run(db, "query", *args).splitlines()]


def row(start, end, text, **extra):
    return dict(start=start, end=end, text=text, **extra)


def lesson(path, blocks, speech=()):
    path.mkdir(parents=True, exist_ok=True)
    (path / "merged.json").write_text(json.dumps({"visual_blocks": blocks, "segments": speech}))
    return path


def test_separate_speech_and_frame_times_and_silent_tail(tmp_path):
    db = tmp_path / "search.db"
    frame = "frames/frame_000001.jpg"
    d = lesson(tmp_path / "代数" / "第一讲", [
        row(0, 8, "移项 u=3", frame_file=frame), row(8, 12, "验算"), row(12, 14, "结果 u=-3"),
    ], [row(8.5, 10, "回顾等式", match="semantic-swap", visual="移项 u=3", visual_index=0)])
    (d / "frames").mkdir()
    (d / frame).touch()
    (d / "math_review.json").write_text('{"conflicts":[{"target":"u","values":["-3","3"]}]}')
    run(db, "index", "--root", tmp_path)
    hit, = query(db, "--text", "等式")
    assert hit["source"] == "代数/第一讲/merged.json"
    assert hit["visual_index"] == 0 and hit["math_review"] == "pending"
    assert hit["visual"]["frame_file"] == frame
    assert (hit["visual"]["start"], hit["visual"]["end"], hit["visual"]["text"]) == (0, 8, "移项 u=3")
    voice, = hit["narration"]
    assert (voice["start"], voice["end"], voice["text"], voice["match"]) == (
        8.5, 10, "回顾等式", "semantic-swap")
    assert query(db, "--text", "等式", "--formula", "u=3") == [hit]
    assert not query(db, "--text", "等式", "--formula", "u=-3")
    tail, = query(db, "--formula", "u=-3")
    assert tail["visual_index"] == 2 and tail["visual"]["start"] == 12
    assert tail["narration"] == []


def test_literal_formula_sign_and_exponent_are_not_lost_to_tokenization(tmp_path):
    db = tmp_path / "search.db"
    expressions = ["u=-3", "u=3", "x²", "x³", "x2"]
    lesson(tmp_path, [row(i, i + 1, text) for i, text in enumerate(expressions)])
    run(db, "index", "--root", tmp_path)
    for text in expressions:
        hit, = query(db, "--formula", text)
        assert hit["visual"]["text"] == text
        assert hit["math_review"] == "unknown"


def test_legacy_text_links_and_frame_times_must_each_be_unique(tmp_path):
    db = tmp_path / "search.db"
    d = lesson(tmp_path / "old", [
        row(0, 5, "重复板书"), row(5, 8, "重复板书"), row(8, 12, "完整证明"),
    ], [row(1, 2, "歧义讲解", visual="重复板书", match="time"),
        row(8, 9, "唯一讲解", visual="完整证明", match="time"),
        row(9, 10, "截断讲解", visual="完整", match="weak")])
    frames = d / "frames"
    frames.mkdir()
    for name in ("frame_000001.jpg", "suspect_001.jpg"):
        (frames / name).touch()
    (frames / "frames.json").write_text(json.dumps({
        "frames": [{"t": t, "file": "frame_000001.jpg"} for t in (0, 5.01, 8)],
        "suspects": [{"t": 0, "file": "suspect_001.jpg"}]}))
    run(db, "index", "--root", tmp_path)
    exact, = query(db, "--text", "唯一讲解")
    assert exact["visual_index"] == 2 and exact["visual"]["frame_file"] == "frames/frame_000001.jpg"
    for text in ("歧义讲解", "截断讲解"):
        hit, = query(db, "--text", text)
        assert hit["visual"] is None
    repeats = query(db, "--text", "重复板书")
    assert {hit["visual_index"] for hit in repeats} == {0, 1}
    assert all(not hit["visual"].get("frame_file") for hit in repeats)


def test_invalid_intervals_do_not_change_original_indices(tmp_path):
    db = tmp_path / "search.db"
    lesson(tmp_path, [row(3, 2, "无效画面"), row(4, 6, "有效画面")],
           [row(-1, 1, "无效语音"), row(4, 5, "正确关联", visual="有效画面", visual_index=1, match="time")])
    run(db, "index", "--root", tmp_path)
    assert not query(db, "--text", "无效")
    hit, = query(db, "--text", "正确关联")
    assert hit["visual_index"] == 1 and hit["visual"]["text"] == "有效画面"


def test_batch_markers_per_lesson_and_refresh(tmp_path):
    db = tmp_path / "search.db"
    blocks = [row(0, 1, "线性代数"), row(1, 2, "线性方程")]
    for name, marker in [("failed", ".failed"), ("waiting", "run_manifest.json"), ("asr", ".asr_done")]:
        (lesson(tmp_path / name, blocks) / marker).write_text("{}")
    done = lesson(tmp_path / "batch", blocks)
    (done / "run_manifest.json").write_text("{}")
    (done / ".done").touch()
    (done / "math_review.json").write_text('{"conflicts":[]}')
    standalone = lesson(tmp_path / "standalone", blocks)
    run(db, "index", "--root", tmp_path)
    assert len(query(db, "--text", "线性", "--limit", "1")) == 1
    hits = query(db, "--text", "线性", "--per-lesson")
    assert len(hits) == 2
    assert {h["source"]: h["math_review"] for h in hits} == {
        "batch/merged.json": "no_conflicts_reported", "standalone/merged.json": "unknown"}
    (standalone / "merged.json").unlink()
    lesson(done, [row(0, 2, "数值分析")])
    run(db, "index", "--root", tmp_path)
    assert not query(db, "--text", "线性")
    assert len(query(db, "--text", "数值分析")) == 1


def test_malformed_lesson_rolls_back_the_whole_refresh(tmp_path):
    db = tmp_path / "search.db"
    first = lesson(tmp_path / "a", [row(0, 1, "原始内容")])
    second = lesson(tmp_path / "b", [row(0, 1, "第二讲")])
    run(db, "index", "--root", tmp_path)
    original = db.read_bytes()
    lesson(first, [row(0, 1, "更新内容")])
    (second / "merged.json").write_text("{")
    run(db, "index", "--root", tmp_path, fail=True)
    assert db.read_bytes() == original
    # Stale hits must not attach to the new file, even after rollback.
    assert not query(db, "--text", "原始内容")
    lesson(first, [row(0, 1, "原始内容")])
    assert len(query(db, "--text", "原始内容")) == 1
    assert not query(db, "--text", "更新内容")


def test_duration_fallback_and_stale_review(tmp_path):
    db = tmp_path / "course.sqlite3"
    d = lesson(tmp_path, [], [row(1, 2, "合法讲解"), row(2, 5, "过期")])
    (d / "subtitles.json").write_text('{"duration":3}')
    run(db, "index", "--root", tmp_path)
    assert not query(db, "--text", "过期")
    hit, = query(db, "--text", "合法讲解")
    assert hit["duration"] == 3 and hit["duration_source"] == "subtitles.json"
    (d / "math_review.json").write_text('{"conflicts":[{}]}')
    assert not query(db, "--text", "合法讲解")
    run(db, "index", "--root", tmp_path)
    hit, = query(db, "--text", "合法讲解")
    assert hit["math_review"] == "pending"


def test_query_never_creates_a_db_and_index_rejects_foreign_databases_and_roots(tmp_path):
    db = tmp_path / "search.db"
    run(db, "query", "--text", "矩阵", fail=True)
    assert not db.exists()
    first = lesson(tmp_path / "first", [row(0, 1, "矩阵")])
    second = lesson(tmp_path / "second", [row(0, 1, "行列式")])
    foreign = tmp_path / "other.db"
    with closing(sqlite3.connect(foreign)) as con:
        con.execute("CREATE TABLE unrelated (id INTEGER)")
    original = foreign.read_bytes()
    run(foreign, "index", "--root", first, fail=True)
    assert foreign.read_bytes() == original
    run(db, "index", "--root", first)
    original = db.read_bytes()
    run(db, "index", "--root", second, fail=True)
    assert len(query(db, "--text", "矩阵")) == 1
    assert db.read_bytes() == original


def test_stale_or_foreign_frame_is_never_returned(tmp_path):
    db = tmp_path / "course.db"
    name = "frames/frame_000001.jpg"
    d = lesson(tmp_path / "a", [row(1, 2, "矩阵", frame_file=name)])
    (d / "frames").mkdir()
    (d / name).write_bytes(b"original")
    (d / "captions.json").write_text("[]")
    manifest = d / "frames/frames.json"
    manifest.write_text(json.dumps({"duration": 3, "frames": [{"t": 1, "file": name}]}))
    run(db, "index", "--root", tmp_path)
    hit, = query(db, "--text", "矩阵")
    assert hit["duration_source"] == "frames/frames.json"
    assert hit["visual"]["frame_file"] == name
    assert "_frame_sha256" not in hit["visual"]
    (d / name).write_bytes(b"unrelated")
    hit, = query(db, "--text", "矩阵")
    assert "frame_file" not in hit["visual"]
    assert hit["visual"]["frame_status"] == "missing_or_changed"
    (d / "captions.json").write_text('[{"text":"changed"}]')
    assert not query(db, "--text", "矩阵")

    manifest.write_text(json.dumps({"frames": [{"t": 2, "file": name}]}))
    run(db, "index", "--root", tmp_path)
    hit, = query(db, "--text", "矩阵")
    assert "frame_file" not in hit["visual"]


def test_nested_sources_respect_episode_boundaries(tmp_path):
    db = tmp_path / "course.db"
    frame = "frames/frame_000001.jpg"
    d = lesson(tmp_path / "a", [row(1, 2, "行列式", frame_file=frame)])
    other = lesson(tmp_path / "b", [])
    for base in (d, other, d / "ocr"):
        (base / "frames").mkdir(parents=True)
        (base / frame).touch()
        (base / "captions.json").write_text("[]")
        (base / "frames/frames.json").write_text(json.dumps({"frames": [{"file": frame, "t": 1}]}))
    path = d / "merged.json"
    merged = json.loads(path.read_text())
    for source in ("../b/captions.json", "../missing/captions.json", str(other / "captions.json")):
        path.write_text(json.dumps(dict(merged, visual_source=source)))
        run(db, "index", "--root", tmp_path)
        hit, = query(db, "--text", "行列式")
        assert "frame_file" not in hit["visual"]
    path.write_text(json.dumps(dict(merged, visual_source="ocr/captions.json")))
    run(db, "index", "--root", tmp_path)
    hit, = query(db, "--text", "行列式")
    assert hit["visual"]["frame_file"] == "ocr/" + frame
    (d / "ocr/frames/frames.json").write_text('{"duration":1}')
    assert not query(db, "--text", "行列式")


def test_formula_cannot_span_ocr_lines_or_reuse_unmatched_slide(tmp_path):
    db = tmp_path / "course.db"
    lesson(tmp_path, [row(1, 3, "x=1\n-2", matched=False), row(8, 9, "y=5")],
           [row(1, 2, "第一句", visual_index=0, visual="x=1\n-2", match="time"),
            row(2, 3, "第二句", visual="y=5", match="time")])
    run(db, "index", "--root", tmp_path)
    assert not query(db, "--formula", "x=1-2")
    assert not query(db, "--text", "第一句", "--formula", "x=1")
    assert not query(db, "--text", "第二句", "--formula", "y=5")
    assert len(query(db, "--formula", "x=1")) == 1
    assert len(query(db, "--formula", "y=5")) == 1
    assert all(not r["visual"] for r in query(db, "--text", "句"))


def test_old_index_requires_refresh_and_never_serializes_bad_duration(tmp_path):
    db = tmp_path / "course.db"
    d = lesson(tmp_path, [row(1, 2, "向量"), row(3, 4, "无文字\n无文字")])
    path = d / "merged.json"
    data = json.loads(path.read_text())
    for duration in (float("inf"), True, -1):
        path.write_text(json.dumps(dict(data, duration=duration)))
        run(db, "index", "--root", tmp_path)
        hit, = query(db, "--text", "向量")
        assert hit["duration"] is None
        assert not query(db, "--text", "无文字")
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("UPDATE v2k_course SET version = 1")
    run(db, "query", "--text", "向量", fail=True)
    run(db, "index", "--root", tmp_path)
    assert len(query(db, "--text", "向量")) == 1
