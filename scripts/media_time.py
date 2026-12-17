"""Shared duration lookup for corpus verification and merged lesson headers."""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def finite_seconds(value) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return seconds if math.isfinite(seconds) else None


def media_duration(d: Path, subtitles) -> tuple[float | None, str | None]:
    """Prefer ffprobe metadata, then the original local video in a batch build."""
    source = read_json(d / "source.json")
    if isinstance(source, dict):
        meta = source.get("format", source)
        duration = finite_seconds(meta.get("duration")) if isinstance(meta, dict) else None
        if duration is not None and duration > 0:
            return duration, "source.json"

    frames = read_json(d / "frames" / "frames.json")
    # New extraction manifests keep the original ffprobe result. This also
    # works when the video has been moved or is no longer mounted.
    if isinstance(frames, dict):
        duration = finite_seconds(frames.get("duration"))
        if duration is not None and duration > 0:
            return duration, "frames/frames.json"
    video = frames.get("video") if isinstance(frames, dict) else None
    if isinstance(video, str) and Path(video).is_absolute() and Path(video).is_file():
        try:
            result = subprocess.run(
                ["ffprobe", "-v", "error", "-protocol_whitelist", "file",
                 "-show_entries", "format=duration", "-of", "csv=p=0", video],
                capture_output=True, text=True, check=True, timeout=10)
            duration = finite_seconds(result.stdout)
            if duration is not None and duration > 0:
                return duration, "ffprobe"
        except (OSError, ValueError, subprocess.SubprocessError):
            pass  # A copied corpus may have no usable source video or ffprobe.

    # FunASR writes the end of the last utterance into duration. Silence
    # after that point can still contain valid visual evidence.
    engine = d / "asr_engine.txt"
    try:
        if engine.is_file() and engine.read_text(encoding="utf-8").startswith("funasr:"):
            return None, None
    except (OSError, UnicodeError):
        return None, None
    if isinstance(subtitles, dict):
        duration = finite_seconds(subtitles.get("duration"))
        if duration is not None and duration > 0:
            return duration, "subtitles.json"
    return None, None
