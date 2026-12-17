"""Interval samples must point back to the input frame, not the filter clock."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import extract_frames as ef  # noqa: E402
import build_notes as bn  # noqa: E402


@pytest.mark.parametrize("old", [False, True])
def test_interval_timestamps(tmp_path, monkeypatch, capsys, old):
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        assert cmd[cmd.index("-vf") + 1] == "fps=0.06666666666666667"
        if "-stats_mux_pre" in cmd:
            if old:
                return subprocess.CompletedProcess(cmd, 1, stderr=b"Unrecognized option 'stats_mux_pre'")
            assert cmd[cmd.index("-stats_mux_pre_fmt") + 1] == "{n} {ptsi} {tbi}"
            Path(cmd[cmd.index("-stats_mux_pre") + 1]).write_text(
                "0 114688 1/15360\n1 345088 1/15360\n")
        for n in (1, 2):
            Path(cmd[-1] % n).touch()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(ef.subprocess, "run", run)
    monkeypatch.setattr(ef, "ffprobe_duration", lambda p: 31.0)
    frames = ef.extract_interval(Path("demo.mp4"), tmp_path, 15.0, None)
    assert [r["t"] for r in frames] == ([7.5, 22.5] if old else [7.466667, 22.466667])
    assert {r["time_source"] for r in frames} == ({"estimated"} if old else {"source_pts"})
    assert len(calls) == (2 if old else 1)
    assert ("estimating" in capsys.readouterr().err) == old
    assert sorted(tmp_path.iterdir()) == [Path(r["file"]) for r in frames]


@pytest.mark.parametrize("row", ["", "0 N/A 1/30", "1 60 1/30", "0 60 1/0", "0 60 0/1", "0 -1 1/30"])
def test_unusable_pts_are_not_misassigned(tmp_path, capsys, row):
    stats = tmp_path / "stats"
    stats.write_text(row)
    assert ef._interval_times(stats, 1, 0.25, 4.0) == ([2.0], "estimated")
    assert "estimating" in capsys.readouterr().err


def test_encoding_error_is_not_retried(tmp_path, monkeypatch):
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1, stderr=b"Invalid input data")

    monkeypatch.setattr(ef.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        ef.extract_interval(Path("bad.mp4"), tmp_path, 6, None)
    assert len(calls) == 1


def test_keep_opening_narration_without_relabeling_frame():
    frames = [{"t": 7.466667, "file": "a.jpg"}, {"t": 22.466667, "file": "b.jpg"}]
    segs = [{"start": t, "end": t + 1, "text": "A spoken explanation of this equation."}
            for t in (0.1, 10, 23)]
    sections = bn.build_sections("", None, None, frames, segs, False, "en", workers=1)
    assert [s["n_lines"] for s in sections] == [2, 1]
    assert sections[0]["t"] == 7.466667


def test_manifest_records_probed_duration_and_repeated_source_pts(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.touch()
    out = tmp_path / "frames"

    def run(cmd, **kwargs):
        assert cmd[cmd.index("-vf") + 1] == "fps=4.0"
        Path(cmd[cmd.index("-stats_mux_pre") + 1]).write_text(
            "0 0 1/2\n1 0 1/2\n2 1 1/2\n3 1 1/2\n")
        for n in range(1, 5):
            Path(cmd[-1] % n).touch()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(ef.subprocess, "run", run)
    monkeypatch.setattr(ef, "ffprobe_duration", lambda p: 1.0)
    monkeypatch.setattr(sys, "argv", ["extract_frames.py", "--video", str(video),
                        "--out-dir", str(out), "--fps", "4"])
    assert ef.main() == 0
    data = json.loads((out / "frames.json").read_text())
    assert data["duration"] == 1.0
    assert [r["t"] for r in data["frames"]] == [0, 0, 0.5, 0.5]
    assert all(r["time_source"] == "source_pts" for r in data["frames"])
