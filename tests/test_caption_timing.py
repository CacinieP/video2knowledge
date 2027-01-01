"""Caption intervals follow the final OCR decisions and source duration."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import extract_frames  # noqa: E402
import mm_caption as mm  # noqa: E402


@pytest.mark.parametrize("before,after", [
    ("f(x) = +3x", "f(x) = -3x"),
    ("x = 3", "x = −3"),
    ("f(x) = x²", "f(x) = x³"),
    ("a₁ = 4", "a₂ = 4"),
    ("a_i = 4", "a_j = 4"),
    ("x^{10}", "x^{11}"),
    ("x^{10}", "x^10"),
    ("a_{12}", "a_12"),
    ("x = 3", "X = 3"),
    ("+x", "-x"),
    ("sin(x)", "-sin(x)"),
    ("x = 3:12", "x = 3:13"),
    ("x < 3", "x > 3"),
    ("p = 1/2", "p = 1/3"),
    ("2^{10} = y", "2^{11} = y"),
    ("2^n", "2^m"),
    ("a1_{2}", "a1_{3}"),
    ("a_{ij}", "a_{ik}"),
    ("a_{1,2}", "a_{1,3}"),
    ("a_{1, 2}", "a_{1, 3}"),
    ("x^{2k}", "x^{2m}"),
    ("x^{2.5}", "x^{2.6}"),
    (r"x^{\alpha}", r"x^{\beta}"),
    ("x^(2)", "x^(3)"),
    ("aᵢ", "aⱼ"),
    ("xⁿ", "xⁱ"),
    (r"\frac{1}{2}", r"\frac{1}{3}"),
    (r"\sqrt{2}", r"\sqrt{3}"),
    (r"x \le 4", r"x \ge 4"),
    ("＋３", "－３"),
    ("AB = C", "BA = C"),
    ("-AB = C", "AB = C"),
    ("- sin x = y", "sin x = y"),
    ("x ∈ A", "x ∉ A"),
    ("P(A∩B) = 1", "P(A∪B) = 1"),
    ("x ≈ 2", "x ≈ 3"),
    ("x - y", "y - x"),
    ("x = 1\ny = 2", "x = 2\ny = 1"),
    ("x = 1\nx = 2", "x = 2\nx = 1"),
])
def test_ocr_keeps_small_formula_edits(before, after):
    context = "Derivation: fix a positive integer and consider the following case.\n"
    assert mm.ocr_texts_differ(context + before, context + after)


def test_ocr_still_drops_near_duplicate_prose():
    assert not mm.ocr_texts_differ("Example: solve for x.\nx = 3", "EXAMPLE solve for X. x=3")
    assert not mm.ocr_texts_differ("Solve for x. x=3 12:01", "Solve for x. x=3 12:02")


@pytest.mark.parametrize("before,after", [
    ("x=3 12:59", "x=3 13:00"),
    ("x = 3\n1", "x = 3\n2"),
    ("12:01\n- example", "12:02\n- example"),
    ("00:01 / 10:00", "00:02 / 10:00"),
    ("x=3 (12:59 / 15:00)", "x=3 (13:00 / 15:00)"),
    ("• item one", "- item one"),
    ("well-known fact", "well known fact"),
    ("*仅此", "- 仅此"),
    ("x=-3", "x=−3"),
    ("x^2", "x²"),
    ("x^{2}", "x²"),
    ("x^{10}", "x¹⁰"),
    ("a_1", "a₁"),
    ("x <= 3", "x ≤ 3"),
    ("x >= 3", r"x \geq 3"),
    ("x * 3", "x × 3"),
    ("a=1\nb=2", "b=2\na=1"),
    ("x=1  y=2", "y=2  x=1"),
])
def test_ocr_ignores_format_and_player_noise(before, after):
    context = "Derivation: fix a positive integer and consider the following case.\n"
    assert not mm.ocr_texts_differ(context + before, context + after)


@pytest.mark.parametrize("mode,starts,appeal,duration,expected,srt_tail", [
    # A 1 fps run with only the initial anchor and a last-second OCR appeal.
    ("dedup", [0.0], 89.0, 89.96, [(0.0, 89.0), (89.0, 89.96)],
     "00:01:29,000 --> 00:01:29,960"),
    ("dedup", [0.0], None, 72.7, [(0.0, 72.7)],
     "00:00:00,000 --> 00:01:12,700"),
    ("interval", [0.0, 0.0, 1.8], None, 3.6, [(0.0, 1.8), (1.8, 3.6)],
     "00:00:01,800 --> 00:00:03,600"),
])
def test_caption_end(monkeypatch, tmp_path, mode, starts, appeal, duration,
                     expected, srt_tail):
    video = tmp_path / "lesson.mp4"
    video.touch()
    frames = tmp_path / "frames"
    frames.mkdir()
    suspect = frames / "suspect.jpg"
    suspect.touch()
    manifest = frames / "frames.json"
    items = []
    for i, t in enumerate(starts):
        jpg = frames / f"{i}.jpg"
        jpg.touch()
        row = {"file": str(jpg), "t": t}
        if mode == "interval":
            row["time_source"] = "source_pts"
        items.append(row)
    manifest.write_text(json.dumps({
        "duration": duration if mode == "interval" else None,
        "frames": items,
        "suspects": [] if appeal is None else [
            {"file": str(suspect), "t": appeal, "anchor_t": starts[0], "dist": 9}
        ],
    }))
    monkeypatch.setattr(sys, "argv", ["mm_caption.py", "--video", str(video),
                        "--out-dir", str(tmp_path), "--mode", mode,
                        "--api-base", "", "--prompt-ocr"])
    monkeypatch.setattr(mm, "ping", lambda *a: None)
    monkeypatch.setattr(mm, "frames_from", lambda *a, **kw: manifest)

    def probe(path):
        assert mode != "interval", "should reuse the duration from frames.json"
        return duration

    monkeypatch.setattr(extract_frames, "ffprobe_duration", probe)
    # Exercise both the main gate and the appeal with a one-symbol edit.
    board = "Derivation: fix a positive integer and consider the following case.\n"
    formulas = [board + "f(x) = +3x", board + "f(x) = -3x"]
    texts = iter(formulas)
    monkeypatch.setattr(mm, "caption_frame", lambda *a: next(texts))
    assert mm.main() == 0
    rows = json.loads((tmp_path / "captions.json").read_text())
    assert [(r["start"], r["end"]) for r in rows] == expected
    assert [r["text"] for r in rows] == formulas[:len(expected)]
    assert srt_tail in (tmp_path / "captions.srt").read_text()
    assert all(r["frame_file"].startswith("frames/") and
               (tmp_path / r["frame_file"]).is_file() for r in rows)
    if appeal is not None:
        assert rows[-1]["frame_file"] == "frames/suspect.jpg"
    if mode == "interval":
        assert all(r["time_source"] == "source_pts" for r in rows)


def test_ocr_cleans_appeals_like_anchors(monkeypatch, tmp_path):
    video = tmp_path / "lecture.mp4"
    video.touch()
    frame = tmp_path / "frame.jpg"
    frame.touch()
    manifest = tmp_path / "frames.json"
    manifest.write_text(json.dumps({
        "duration": 5, "frames": [{"file": str(frame), "t": 0}],
        "suspects": [{"file": str(frame), "t": t, "anchor_t": 0}
                     for t in (1, 2, 3)],
    }))
    table = "| Topic | Formula |\n| --- | --- |\n| Signed term | x = -3 |"
    texts = iter([table, table, "| --- | --- |", table.replace("-3", "+3")])
    monkeypatch.setattr(sys, "argv", ["mm_caption.py", "--video", str(video),
                        "--out-dir", str(tmp_path), "--mode", "dedup",
                        "--api-base", "", "--prompt-ocr"])
    monkeypatch.setattr(mm, "ping", lambda *a: None)
    monkeypatch.setattr(mm, "frames_from", lambda *a, **kw: manifest)
    monkeypatch.setattr(mm, "caption_frame", lambda *a: next(texts))
    assert mm.main() == 0
    rows = json.loads((tmp_path / "captions.json").read_text())
    assert [(r["start"], r["end"]) for r in rows] == [(0, 3), (3, 5)]
    assert [r["text"] for r in rows] == [
        f"| Topic | Formula |\n| Signed term | x = {term} |" for term in ("-3", "+3")]


@pytest.mark.parametrize("dedup,expected", [
    (True, [0, 1, 3, 6]),
    (False, [0, 1, 2, 3, 6]),
])
def test_appeal_recovers_short_edit_before_original_returns(monkeypatch, tmp_path,
                                                           dedup, expected):
    """The original at 3 s must end the appeal even if identical to the first frame."""
    video = tmp_path / "lecture.mp4"
    video.touch()
    manifest = tmp_path / "frames.json"

    def frame(t):
        path = tmp_path / f"{t}.jpg"
        path.touch()
        return {"file": str(path), "t": t}

    manifest.write_text(json.dumps({
        "duration": 8, "frames": [frame(t) for t in (0, 3, 6)],
        "suspects": [{**frame(t), "anchor_t": 0} for t in (2, 1)],
    }))
    board = "Derivation: fix a positive integer and consider the following case.\n"
    values = {t: board + ("x=3" if t in (0, 3) else "x=-3") for t in (0, 1, 2, 3, 6)}
    argv = ["mm_caption.py", "--video", str(video), "--out-dir", str(tmp_path),
            "--mode", "dedup", "--api-base", "", "--prompt-ocr"]
    monkeypatch.setattr(sys, "argv", argv if dedup else argv + ["--no-ocr-dedup"])
    monkeypatch.setattr(mm, "ping", lambda *a: None)
    monkeypatch.setattr(mm, "frames_from", lambda *a, **kw: manifest)
    monkeypatch.setattr(mm, "caption_frame", lambda host, model, jpg, *a: values[int(jpg.stem)])
    assert mm.main() == 0
    rows = json.loads((tmp_path / "captions.json").read_text())
    assert [(r["start"], r["end"], r["text"]) for r in rows] == [
        (t, end, values[t]) for t, end in zip(expected, [*expected[1:], 8])]
