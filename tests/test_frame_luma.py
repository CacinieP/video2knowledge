"""Exercise both FFmpeg luminance checks on slides and near-blank transitions."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import extract_frames as ef  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")


def video(tmp_path, frames):
    path = tmp_path / "board.mkv"
    h, w = frames[0].shape
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray",
         "-s", f"{w}x{h}", "-r", "1", "-i", "-", "-c:v", "ffv1", str(path)],
        input=b"".join(frame.tobytes() for frame in frames), check=True,
    )
    return path


def slide(background):
    # Dark strokes cover less than 1% of a slide. A white slide with this
    # content still has a mean above 250.
    px = np.full((432, 768), background, dtype=np.uint8)
    px[62:69, 48:360] = 30
    px[100:104, 48:200] = 30
    return px


def test_pale_slide_preserves_luminance_through_both_downscales(tmp_path):
    board = slide(225)
    path = video(tmp_path, [board] * 2)
    _, _, light = ef._hash_all_frames(path, 1)[0]
    assert light == pytest.approx(board.mean(), abs=3)
    frames = ef.extract_dedup(path, tmp_path, 1, 10, 360)
    assert [f["t"] for f in frames] == [0.0]
    assert ef._jpg_luma(Path(frames[0]["file"])) == pytest.approx(board.mean(), abs=3)


@pytest.mark.parametrize("size", [8, 16])
def test_whiteboard_after_flash_and_dark_fade(tmp_path, size):
    board = slide(255)
    flash = np.full_like(board, 255)
    flash[50:57, 120:127] = 10  # cursor alone should not pass
    path = video(tmp_path, [np.zeros_like(board), board // 32, flash, board, board])
    frames = ef.extract_dedup(path, tmp_path, 1, 10, 360, hash_size=size)
    assert [f["t"] for f in frames] == [3.0]


@pytest.mark.parametrize("background", [0, 255])
def test_final_seek_retry_cannot_approve_blank_jpeg(tmp_path, background):
    blank = np.full((144, 256), background, dtype=np.uint8)
    path = video(tmp_path, [blank] * 7)
    jpg = tmp_path / "retry.jpg"
    assert not ef._extract_jpg_settled(path, 4, jpg, 1)
    assert not jpg.exists()


def test_blank_pale_slide_with_cursor_stays_blank(tmp_path):
    blank = np.full((432, 768), 225, dtype=np.uint8)
    blank[160:167, 300:307] = 30
    path = video(tmp_path, [blank] * 2)
    assert ef.extract_dedup(path, tmp_path, 1, 10, 360) == []


def test_blank_seek_retry_records_decoded_pts_and_keeps_order(tmp_path, monkeypatch):
    board = slide(225)
    dark = np.zeros_like(board)
    path = video(tmp_path, [dark, board, dark, board, dark])
    # Force the first and last coarse samples onto a blank frame. Seeking
    # at 0.5 s really returns a frame at 1 s. A 4 s retry lands back on 3 s.
    monkeypatch.setattr(ef, "cap_by_time", lambda *a, **kw: [0., 1., 4.])
    frames = ef.extract_dedup(path, tmp_path, 1, 10, 360, duration=5)
    assert [r["t"] for r in frames] == [1, 3]
    assert all(r["time_source"] == "source_pts" for r in frames)
    assert frames[0]["requested_t"] == 0
    assert len(list(tmp_path.glob("frame_*.jpg"))) == 2


def test_boundary_cannot_be_reused_after_black_tail(tmp_path):
    board = slide(225)
    dark = np.zeros_like(board)
    path = video(tmp_path, [dark, board, dark])
    jpg = tmp_path / "tail.jpg"
    row = {}
    assert ef._extract_jpg_settled(path, 2, jpg, 1, record=row)
    assert row == {"requested_t": 2, "t": 1, "time_source": "source_pts"}
    assert not ef._extract_jpg_settled(path, 2, jpg, 1, lower=1)
    assert not ef._extract_jpg_settled(path, 0, jpg, 1, upper=1)
    assert not jpg.exists()


def test_appeals_use_actual_pts_inside_anchor_window(tmp_path, monkeypatch):
    board = slide(225)
    dark = np.zeros_like(board)
    path = video(tmp_path, [dark, board, dark, board, dark, board])
    out = tmp_path / "frames"

    def fake_dedup(*args, suspects_out, **kwargs):
        suspects_out.extend([{"t": t, "anchor_t": 0, "dist": 7} for t in (2, 4)])
        return [{"requested_t": 0, "t": 1}, {"t": 5}]

    monkeypatch.setattr(ef, "extract_dedup", fake_dedup)
    monkeypatch.setattr(sys, "argv", ["extract_frames", "--video", str(path),
                                      "--out-dir", str(out), "--mode", "dedup"])
    assert ef.main() == 0
    row, = json.loads((out / "frames.json").read_text())["suspects"]
    assert row["anchor_t"] == 1 and row["t"] == 3 and row["requested_t"] == 2
    assert row["time_source"] == "source_pts"
    assert len(list(out.glob("suspect_*.jpg"))) == 1


@pytest.mark.parametrize("background", [225, 255])
@pytest.mark.parametrize("size", [8, 16])
def test_narrow_ink_within_one_thumbnail_cell_survives(tmp_path, background, size):
    blank = np.full((432, 768), background, dtype=np.uint8)
    cursor = blank.copy()
    cursor[50:57, 120:127] = 10
    ink = blank.copy()
    ink[175:201, 48:52] = ink[175:201, 55:59] = 30
    path = video(tmp_path, [blank, cursor, ink, ink])
    frames = ef.extract_dedup(path, tmp_path, 1, 10, 360, hash_size=size)
    assert [r["t"] for r in frames] == [2]


def test_missing_pts_uses_successful_seek_and_marks_estimate(tmp_path, monkeypatch):
    jpg = tmp_path / "fallback.jpg"

    def fake_run(cmd, **kwargs):
        jpg.write_bytes(b"placeholder")
        return subprocess.CompletedProcess(cmd, 0, stderr="")

    checks = iter([0.0, 100.0])
    monkeypatch.setattr(ef.subprocess, "run", fake_run)
    monkeypatch.setattr(ef, "_jpg_luma", lambda _: next(checks))
    row = {}
    assert ef._extract_jpg_settled(tmp_path / "source.mkv", 1, jpg, 2, record=row)
    assert row == {"requested_t": 1, "t": 1.25, "time_source": "estimated"}
