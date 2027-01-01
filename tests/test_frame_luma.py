"""Exercise both FFmpeg luminance checks on slides and near-blank transitions."""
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
