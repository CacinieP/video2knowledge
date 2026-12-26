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
    ("x < 3", "x > 3"),
    ("p = 1/2", "p = 1/3"),
])
def test_ocr_keeps_small_formula_edits(before, after):
    context = "Derivation: fix a positive integer and consider the following case.\n"
    assert mm.ocr_texts_differ(context + before, context + after)


def test_ocr_still_drops_near_duplicate_prose():
    assert not mm.ocr_texts_differ("Example: solve for x.\nx = 3", "EXAMPLE solve for X. x=3")
    assert not mm.ocr_texts_differ("Solve for x. x=3 12:01", "Solve for x. x=3 12:02")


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
    texts = iter([board + "f(x) = +3x", board + "f(x) = -3x"])
    monkeypatch.setattr(mm, "caption_frame", lambda *a: next(texts))
    assert mm.main() == 0
    rows = json.loads((tmp_path / "captions.json").read_text())
    assert [(r["start"], r["end"]) for r in rows] == expected
    assert srt_tail in (tmp_path / "captions.srt").read_text()
    assert all(r["frame_file"].startswith("frames/") and
               (tmp_path / r["frame_file"]).is_file() for r in rows)
    if appeal is not None:
        assert rows[-1]["frame_file"] == "frames/suspect.jpg"
    if mode == "interval":
        assert all(r["time_source"] == "source_pts" for r in rows)
