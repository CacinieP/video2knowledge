#!/usr/bin/env python3
"""extract_frames.py — sample representative frames from a video.

Two modes:
  - interval (default): uniform `fps=1/interval` sampling. Record source PTS
    where available, with an explicit estimate on older FFmpeg builds.
  - dedup:               DENSE uniform sampling + perceptual-hash (dHash) dedup.
                         Samples at --dedup-fps (default 1fps), computes a
                         (--hash-size)^2-bit dHash per frame (default 8 -> 64
                         bits; --hash-mode dual appends an aHash for flat /
                         gradient content dHash cannot see), and keeps only
                         frames whose Hamming distance from the last KEPT
                         frame exceeds --dedup-hamming. A detected change is
                         not kept at its FIRST frame: the extractor waits for
                         the frame to SETTLE (its successor is nearly
                         identical), so fade/slide animations are captured in
                         their final stable state, not mid-transition. Finally
                         caps to --max-frames (see extract_frames.cap_by_time).

`dedup` is the GENERAL mode for slide/PPT/screencast/talking-head videos: it needs
no scene-detection threshold tuning (which fails on fade animations and varies per
video), and its frame count is bounded by --max-frames so downstream VLM cost stays
predictable on any input. JPEG timestamps use decoded PTS after seek retries.

Output: <out_dir>/frame_%06d.jpg  +  frames.json
frames.json = {"video","duration","mode","interval","fps","dedup_fps","dedup_hamming",
               "max_frames","count","frames":[{"file","t"}, ...]} so downstream
scripts (mm_caption.py) can pair each image with its timestamp. Both modes
also include "time_source" ("source_pts" or "estimated").

Usage:
    python3 extract_frames.py --video in.mp4 --out-dir frames --interval 2.0
    python3 extract_frames.py --video slides.mp4 --out-dir frames --mode dedup
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np


def ffprobe_duration(video: Path) -> float:
    r = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(video),
        ],
        capture_output=True, text=True, check=True,
    )
    duration = float(r.stdout.strip())
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Expected a finite, positive video duration")
    return duration


# --- dHash (no Pillow / image deps) ------------------------------------------
# (n+1)x n grayscale -> each row: pixel[j+1] > pixel[j] -> n*n bits (8 -> 64).

def read_pgm(data: bytes) -> np.ndarray:
    """Minimal PGM (P5) reader: returns (h,w) uint8 array."""
    assert data[:2] == b"P5", "expected P5 pgm"
    idx = 2
    tokens = []
    while len(tokens) < 3:
        while data[idx:idx + 1] in (b" ", b"\n", b"\t", b"\r"):
            idx += 1
        if data[idx:idx + 1] == b"#":
            while data[idx:idx + 1] not in (b"\n", b""):
                idx += 1
            continue
        start = idx
        while data[idx:idx + 1] not in (b" ", b"\n", b"\t", b"\r"):
            idx += 1
        tokens.append(int(data[start:idx]))
    w, h, _maxval = tokens
    idx += 1  # single whitespace after maxval
    return np.frombuffer(data[idx:idx + w * h], dtype=np.uint8).reshape(h, w)


def _dhash_bits(pix: np.ndarray) -> np.ndarray:
    """(n+1) x n -> n*n-bit flat bool array (left<right per row)."""
    return (pix[:, 1:] > pix[:, :-1]).ravel()


def _ahash_bits(pix: np.ndarray) -> np.ndarray:
    """(n+1) x n -> n*n-bit flat bool array (pixel > mean, left n columns).

    dHash is blind to horizontally-monotone content (solid colors, single-axis
    gradients: every row comparison has the same sign -> flat hash at ANY
    size). aHash sees overall brightness structure, so it catches exactly the
    content dHash misses. In dual mode both are concatenated; thresholds are
    then over 2*n^2 bits, so scale --dedup-hamming ~2x (e.g. 20 for n=8).
    """
    block = pix[:, :-1]
    return (block > block.mean()).ravel()


def _hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


# --- sampling ----------------------------------------------------------------

def cap_by_time(ts: list[float], max_frames: int, fps: float = 1.0,
                gap: float | None = None) -> list[float]:
    """Cap kept-frame timestamps to `max_frames` by cluster-stratified selection
    instead of blind uniform downsampling.

    Frames are clustered by time gaps (a gap > `gap` seconds starts a new
    cluster: a burst of changes within a few seconds is one "topic burst").
    When there are more clusters than budget, bursts are stratified evenly
    across the timeline (each represented by its settled final frame) so no
    part of the video is dropped. Otherwise every cluster keeps at least its
    FINAL frame (the settled state of that burst); the remaining budget is
    distributed across clusters in proportion to their size, and picks inside
    a cluster are spread evenly (first and last always included). A 100-frame
    animation burst therefore no longer starves isolated key slides of budget,
    and every burst keeps its most complete state even under pressure.

    `gap` defaults to max(5.0, 2/fps) seconds. Returns the selected timestamps
    in order. Also imported by build_notes.py to cap key frames for notes.
    """
    if max_frames <= 0 or len(ts) <= max_frames:
        return list(ts)
    g = gap if gap is not None else max(5.0, 2.0 / fps)
    clusters: list[list[float]] = [[ts[0]]]
    for prev, t in zip(ts, ts[1:]):
        if t - prev > g:
            clusters.append([t])
        else:
            clusters[-1].append(t)
    if len(clusters) > max_frames:
        # More topic bursts than budget: picking the LARGEST bursts starves
        # isolated single-slide clusters (a slide-lecture's one-frame-per-slide
        # intro loses to any multi-frame demo burst, blanking the first third
        # of the video). Stratify over TIME instead: evenly spaced target
        # points across the timeline, each mapped to the burst whose settled
        # (final) frame is closest, so the capped set reads start-to-end.
        finals = [c[-1] for c in clusters]
        span = finals[-1] - finals[0]
        if max_frames > 1 and span > 0:
            targets = [finals[0] + span * i / (max_frames - 1)
                       for i in range(max_frames)]
        else:
            targets = [finals[0]] * max_frames
        picked: list[float] = []
        for tgt in targets:
            rest = [t for t in finals if t not in picked]
            if not rest:
                break
            picked.append(min(rest, key=lambda t: abs(t - tgt)))
        return sorted(picked)
    # Guarantee the final frame of every cluster, then hand out the remaining
    # budget proportionally to (size - 1) via largest-remainder rounding.
    weights = [len(c) - 1 for c in clusters]
    remaining = max_frames - len(clusters)
    total = sum(weights)
    raw = [remaining * w / total for w in weights] if total else [0.0] * len(clusters)
    add = [int(r) for r in raw]
    by_frac = sorted(range(len(clusters)), key=lambda i: -(raw[i] - add[i]))
    for i in by_frac[:remaining - sum(add)]:
        add[i] += 1
    out: list[float] = []
    for c, a in zip(clusters, add):
        k = 1 + a
        if k == 1:
            out.append(c[-1])
        else:  # even spread, first and last of the burst always included
            step = (len(c) - 1) / (k - 1)
            out.extend(c[round(j * step)] for j in range(k))
    return out


def _interval_times(stats: Path, count: int, fps: float, duration: float) -> tuple[list[float], str]:
    """Use input timestamps, never the fps filter's renumbered output PTS."""
    times = []
    try:
        for row in stats.read_text(encoding="ascii").splitlines():
            index, pts, timebase = row.split()
            scale = Fraction(timebase)
            if scale <= 0:
                raise ValueError
            t = round(float(int(pts) * scale), 6)
            # Upsampling can legitimately repeat a single input frame.
            if int(index) != len(times) or not 0 <= t < duration or (times and t < times[-1]):
                raise ValueError
            times.append(t)
        if len(times) == count:
            return times, "source_pts"
    except (OSError, ValueError, ZeroDivisionError, OverflowError):
        pass
    # Older FFmpeg builds lack -stats_mux_pre. The fps filter with default
    # rounding picks the last input just before the middle of each interval.
    print("[warn] missing or invalid FFmpeg source PTS; estimating interval timestamps",
          file=sys.stderr)
    times = [round(min((i + 0.5) / fps, max(0, duration - 0.001)), 6)
             for i in range(count)]
    return times, "estimated"


def extract_interval(video: Path, out_dir: Path, interval: float, fps_filter: float | None,
                     *, duration: float | None = None) -> list[dict]:
    """Sample the same JPEGs and map each output packet to its source frame."""
    fps = fps_filter if fps_filter is not None else 1.0 / interval
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video),
           "-vf", f"fps={fps}", "-q:v", "3"]
    output = ["-y", str(out_dir / "frame_%06d.jpg")]
    with tempfile.TemporaryDirectory(dir=out_dir) as td:
        stats = Path(td) / "pts.txt"
        flags = ["-stats_mux_pre", str(stats), "-stats_mux_pre_fmt", "{n} {ptsi} {tbi}"]
        result = subprocess.run(cmd + flags + output, stderr=subprocess.PIPE)
        if result.returncode:
            if (b"stats_mux_pre" not in result.stderr
                    and b"Invalid format directive" not in result.stderr):
                print(result.stderr.decode(errors="replace"), file=sys.stderr)
                result.check_returncode()
            stats.unlink(missing_ok=True)
            subprocess.run(cmd + output, check=True)
        frames = sorted(out_dir.glob("frame_*.jpg"))
        if duration is None:
            duration = ffprobe_duration(video)
        times, source = _interval_times(stats, len(frames), fps, duration)
    return [{"file": str(f), "t": t, "time_source": source} for f, t in zip(frames, times)]


def _iter_pgm_frames(pipe):
    """Strict streaming PGM (P5) frame reader.

    Reads each frame's header, then EXACTLY width*height pixel bytes. Never
    scans pixel data for the b"P5\n" magic: a pixel sequence like 0x50 0x35
    0x0A must not truncate the stream — the previous blob.split(b"P5\\n")
    parser did exactly that, silently dropping everything after the
    accidental match (observed as "missing content" on long batches).
    Yields (pixels ndarray, w, h); returns at clean EOF.
    """
    def read_exactly(n: int) -> bytes | None:
        buf = bytearray()
        while len(buf) < n:
            chunk = pipe.read(n - len(buf))
            if not chunk:
                return bytes(buf) if buf else None
            buf += chunk
        return bytes(buf)

    while True:
        magic = read_exactly(2)
        if magic is None:
            return  # clean EOF between frames
        if magic != b"P5":
            raise ValueError(f"bad PGM magic in stream: {magic!r}")
        vals: list[int] = []
        cur = bytearray()
        while len(vals) < 3:  # width, height, maxval
            b = read_exactly(1)
            if b is None:
                return
            if b == b"#":  # comment to end of line
                while (c := read_exactly(1)) is not None and c != b"\n":
                    pass
                continue
            if b.isspace():
                if cur:
                    vals.append(int(bytes(cur)))
                    cur = bytearray()
                # the whitespace terminating maxval is also the single
                # separator before pixel data (ffmpeg's exact format)
            else:
                cur += b
        pw, ph, _maxval = vals
        pix = read_exactly(pw * ph)
        if pix is None or len(pix) < pw * ph:
            return  # truncated trailing frame — stop
        yield np.frombuffer(pix, dtype=np.uint8).reshape(ph, pw), pw, ph


BLANK_RANGE = (16.0, 240.0)


def _gray_thumbnail(w: int, h: int) -> str:
    # Intense downscaling with FFmpeg's default kernel can push a 225-gray
    # page above 240. Area averaging preserves the background luminance.
    return f"scale={w}:{h}:flags=area,format=gray"


def _gate_luma(px: np.ndarray) -> float:
    """Luma used only for blank checks, accounting for light backgrounds."""
    mean = float(px.mean())
    if mean < 224:
        return mean
    # A short formula may occupy just one 9x8 cell. Measure the dark
    # area across all cells, discounting two luma levels of codec noise.
    # 0.07 is roughly 100 black pixels on a 768x432 white page, more than
    # a 7x7 cursor. Normalizing by cell count also works for 17x16 hashes.
    if np.maximum(mean - 2.0 - px, 0).mean() < 0.07:
        return 255.0
    return min(mean, BLANK_RANGE[1])


def _hash_all_frames(video: Path, fps: float, hash_size: int = 8,
                     hash_mode: str = "dhash") -> list[tuple[int, np.ndarray, float]]:
    """Return [(frame_index_0based, hash_bits, gate_luma)] for every frame at
    `fps`.

    Streams an ffmpeg PGM pipe ((n+1) x n grayscale) so hashing needs no image
    lib and no full-video buffering. hash_mode 'dual' concatenates dHash +
    aHash (2*n^2 bits) to cover content that is horizontally monotone
    (invisible to dHash alone). gate_luma feeds the blank-frame gate in
    _find_settled.
    """
    w, h = hash_size + 1, hash_size
    proc = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video),
         "-vf", f"fps={fps},{_gray_thumbnail(w, h)}", "-f", "image2pipe",
         "-vcodec", "pgm", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    out = []
    idx = 0
    try:
        assert proc.stdout is not None
        for px, _pw, _ph in _iter_pgm_frames(proc.stdout):
            bits = _dhash_bits(px)
            if hash_mode == "dual":
                bits = np.concatenate([bits, _ahash_bits(px)])
            out.append((idx, bits, _gate_luma(px)))
            idx += 1
    finally:
        if proc.stdout:
            proc.stdout.close()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg pgm pipe exited {proc.returncode}")
    return out


def _find_settled(all_hashes: list[tuple[int, np.ndarray, float]], start: int,
                  settle_eps: int, window_frames: int,
                  blank: tuple[float, float] = BLANK_RANGE
                  ) -> tuple[int, np.ndarray]:
    """From a change detected at `start`, return the first frame that SETTLES:
    its immediate successor is nearly identical (Hamming <= settle_eps) AND it
    is not a blank/flash frame (gate luma outside `blank`).

    A hard cut settles at `start` itself; a fade/scroll transition advances
    until consecutive frames stop moving (bounded by `window_frames`). The
    blank gate matters because sign-based hashes (dHash/aHash) are invariant
    to uniform brightness scaling: a frame at 1% into a fade from black hashes
    identically to the fully-lit slide, so without the gate the extractor
    would happily keep a visually black JPEG. If nothing settles within the
    window, fall back to the frame where change was first detected.
    """
    end = min(start + window_frames, len(all_hashes) - 1)
    for k in range(start, end + 1):
        _idx, bits, mean = all_hashes[k]
        if not (blank[0] <= mean <= blank[1]):
            continue
        nxt = all_hashes[k + 1] if k + 1 < len(all_hashes) else None
        if nxt is None or _hamming(nxt[1], bits) <= settle_eps:
            return all_hashes[k][0], bits
    return all_hashes[start][0], all_hashes[start][1]


def _jpg_luma(jpg: Path) -> float:
    """Check the final JPEG with the same blank gate as the hash stream."""
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(jpg), "-vf", _gray_thumbnail(9, 8),
         "-f", "image2pipe", "-vcodec", "pgm", "-"],
        capture_output=True, check=True,
    )
    return _gate_luma(read_pgm(r.stdout))


def _extract_jpg_settled(video: Path, t: float, jpg: Path, fps: float,
                         blank: tuple[float, float] = BLANK_RANGE, *,
                         record: dict | None = None, lower: float = -1,
                         upper: float = math.inf) -> bool:
    """Write one JPEG at `t`; retry around `t` until we get a usable frame.

    Two distinct failure modes, both seen in the wild:

    1. The frame decodes but is blank/black (the fps-filter's renumbered
       timestamps can point the seek a fraction of a sample EARLIER than the
       frame the hash actually saw mid-fade) -> retry slightly later.
    2. ffmpeg FAILS outright. An fps-filter timestamp landing in the last ~1 s
       of the stream breaks fast seek on H.264 ("co located POCs unavailable",
       exit -22) because there is no following frame to anchor the decode. Tail
       emission always picks such a timestamp, so this is the common case, not
       the exotic one. It must retry BACKWARD, and it must not raise: with
       check=True a single tail frame aborted the whole run, and since main()
       rmtree's the out-dir first that lost EVERY frame of the video.

    Only accept timestamps strictly between lower and upper. Record the PTS
    of the first frame decoded after a successful seek, not the candidate
    that triggered it. Return True if a usable JPEG was written.
    """
    # forward first (mode 1), then backward (mode 2), then wider backward
    cands = [t, t + 0.5 / fps, t + 1.0 / fps,
             t - 0.5 / fps, t - 1.0 / fps, t - 2.0, t - 4.0]
    for tt in cands:
        if tt < 0:
            continue
        # -ss may land between source frames. Keep the input clock (relative
        # to the start of the media) and avoid rounded showinfo pts_time.
        r = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "info", "-nostats",
             "-ss", f"{tt:.3f}", "-copyts", "-start_at_zero", "-i", str(video),
             "-vf", "settb=AVTB,showinfo", "-frames:v", "1",
             "-q:v", "3", "-y", str(jpg)],
            capture_output=True, text=True, errors="replace",
        )
        if r.returncode != 0 or not jpg.exists() or jpg.stat().st_size == 0:
            jpg.unlink(missing_ok=True)   # never leave a 0-byte frame behind
            continue
        pts = re.search(r"Parsed_showinfo_.*?\]\s*n:\s*0\s+pts:\s*(-?\d+)\b", r.stderr)
        actual = int(pts[1]) / 1_000_000 if pts else round(tt, 3)
        if 0 <= actual and lower < actual < upper and blank[0] <= _jpg_luma(jpg) <= blank[1]:
            if record is not None:
                record.update(t=actual, time_source="source_pts" if pts else "estimated")
                if actual != t:
                    record["requested_t"] = t
            return True
        jpg.unlink(missing_ok=True)
    return False


def extract_dedup(video: Path, out_dir: Path, fps: float, hamming: int,
                  max_frames: int, hash_size: int = 8, hash_mode: str = "dhash",
                  settle_window: float = 2.0, settle_eps: int = 0,
                  tail_eps: int = 0,
                  suspects_out: list | None = None, *, duration: float = math.inf) -> list[dict]:
    """Dense uniform sampling + dHash dedup + settle + cap to max_frames.

    Returns records with accurate timestamps. A frame is kept when its dHash
    differs from the last KEPT frame by > `hamming` bits, but the kept frame is
    the first SETTLED one after the change (successor nearly identical), so
    transition mid-states (fade halfway, slide mid-animation) are skipped.
    Independent of scene-detection thresholds -> works on any video style.

    Tail emission: when a change is accepted we also keep the LAST sample of
    the previous similar-run (its final state, carrying any micro-edits that
    individually stayed below `hamming` — a number changed, one bullet added).
    Gated three ways so drift crossings don't flood: the tail must differ from
    the old anchor by > tail_eps, be itself settled, and be far from the
    incoming anchor (> hamming) so gradual evolution already covered by the
    next anchor does not double up. The end of the video gets the same
    final-state treatment.
    """
    all_hashes = _hash_all_frames(video, fps, hash_size, hash_mode)
    if not all_hashes:
        return []
    # frame i (0-based) at `fps` -> timestamp i/fps (fps sampling is uniform)
    def t_of(i: int) -> float:
        return round(i / fps, 3)

    eps = settle_eps or max(2, hamming // 5)
    window_frames = max(1, int(settle_window * fps))
    t_eps = tail_eps or max(3, hamming // 4)

    def _tail_of(k: int, anchor_bits: np.ndarray, anchor_i: int,
                 incoming: np.ndarray | None = None) -> int | None:
        """Final-state sample of the run ending right before change at `k`.

        Returns its index, or None when the tail carries nothing the anchors
        missed (pure noise run), is a transition mid-state, is blank, or is a
        near-neighbour of the incoming anchor (gradual drift case).
        """
        if k < 2 or k - 1 <= anchor_i:
            return None
        _i, tb, tmean = all_hashes[k - 1]
        _pi, pb, _pm = all_hashes[k - 2]
        if not (BLANK_RANGE[0] <= tmean <= BLANK_RANGE[1]):
            return None
        if _hamming(tb, anchor_bits) <= t_eps:
            return None          # run never accumulated real change
        if _hamming(tb, pb) > eps:
            return None          # tail itself mid-transition
        if incoming is not None and _hamming(tb, incoming) <= hamming:
            return None          # next anchor already covers this state
        return k - 1

    # Keep the first NON-BLANK frame (intro fades often start with black);
    # fall back to frame 0 if the whole head is blank.
    first = 0
    for k in range(min(10, len(all_hashes))):
        if BLANK_RANGE[0] <= all_hashes[k][2] <= BLANK_RANGE[1]:
            first = k
            break
    kept_idx = [all_hashes[first][0]]
    last = all_hashes[first][1]
    last_i = all_hashes[first][0]
    # appeals: the FINAL dropped sample of each run whose accumulated distance
    # from its anchor exceeds appeal_floor but was never kept (tail gate
    # rejected it, or dist stayed under `hamming`). Hash-blind 误伤 repair is
    # content-level and ASR-free, so silent videos are covered too; mm_caption
    # OCRs each suspect and admits it iff its text differs from the anchor's.
    appeal_floor = max(4, hamming // 5)
    suspects = suspects_out if suspects_out is not None else []

    def _suspect_of(run_final: int, excluded: int | None) -> None:
        if run_final <= last_i or run_final == excluded or run_final < 1:
            return
        _ri, rb, rmean = all_hashes[run_final]
        if not (BLANK_RANGE[0] <= rmean <= BLANK_RANGE[1]):
            return
        d = _hamming(rb, all_hashes[last_i][1])
        if d > appeal_floor:
            suspects.append({"t": t_of(run_final), "anchor_t": t_of(last_i),
                             "dist": d})

    i = first + 1
    while i < len(all_hashes):
        idx, h, _mean = all_hashes[i]
        if _hamming(h, last) > hamming:
            j, hs = _find_settled(all_hashes, i, eps, window_frames)
            # settle may walk back to (nearly) the previously kept picture
            # (animation returning to its start) — re-check before keeping
            if _hamming(hs, last) > hamming:
                tk = _tail_of(i, last, last_i, hs)
                if tk is not None:
                    kept_idx.append(tk)
                _suspect_of(i - 1, tk)
                kept_idx.append(j)
                last = hs
                last_i = j
            i = j + 1
        else:
            i += 1

    # final state of the video's last run (post-anchor micro-edits included)
    tk = _tail_of(len(all_hashes), last, last_i)
    if tk is not None:
        kept_idx.append(tk)
    _suspect_of(len(all_hashes) - 1, tk)

    kept_idx = cap_by_time([t_of(i) for i in kept_idx], max_frames, fps=fps)

    # Extract each kept frame precisely at its timestamp via -ss seek + 1 frame.
    records = []
    for n, t in enumerate(kept_idx, 1):
        jpg = out_dir / f"frame_{n:06d}.jpg"
        # -ss before -i for fast seek; blank frames (fade mid-states) retry later.
        row = {"file": str(jpg), "t": t}
        previous = records[-1]["t"] if records else -1
        if _extract_jpg_settled(video, t, jpg, fps, record=row, lower=previous,
                                upper=duration) and jpg.exists():
            records.append(row)
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--mode", choices=["interval", "dedup"], default="interval",
                    help="sampling mode: interval (uniform fps) or dedup "
                         "(dense sample + perceptual-hash dedup; general-purpose)")
    # interval-mode args
    ap.add_argument("--interval", type=float, default=2.0,
                    help="seconds between frames (default 2.0, interval mode)")
    ap.add_argument("--fps", type=float, default=None,
                    help="explicit fps filter (overrides --interval, interval mode)")
    # dedup-mode args
    ap.add_argument("--dedup-fps", type=float, default=1.0,
                    help="dense sample rate in dedup mode (default 1.0 fps). "
                         "Raise for fast-changing video, keep low for slides.")
    ap.add_argument("--dedup-hamming", type=int, default=10,
                    help="keep a frame iff dHash Hamming distance from last kept "
                         "frame exceeds this (default 10 of 64 bits; scale ~4x "
                         "for --hash-size 16). Lower=more frames.")
    ap.add_argument("--max-frames", type=int, default=360,
                    help="hard cap on kept frames (default 360, covers a 3h "
                         "lecture at measured slide-change density). Bounded "
                         "VLM cost; cluster-stratified when exceeded.")
    ap.add_argument("--hash-size", type=int, default=8,
                    help="dHash size: (n+1) x n grayscale -> n*n-bit hash "
                         "(default 8 = 64 bits). Raise to 16 (256 bits) to catch "
                         "small-but-important changes on dense slides.")
    ap.add_argument("--hash-mode", choices=["dhash", "dual"], default="dhash",
                    help="dhash: gradient hash only (default). dual: dHash+aHash "
                         "concatenated (2*n^2 bits) — use when dHash misses "
                         "changes on flat/gradient content; scale --dedup-hamming "
                         "~2x in dual mode (e.g. 20 for n=8).")
    ap.add_argument("--settle-window", type=float, default=2.0,
                    help="seconds to wait for a changed frame to settle before "
                         "keeping it (default 2.0; transitions longer than this "
                         "keep the frame where change was first detected)")
    ap.add_argument("--settle-eps", type=int, default=0,
                    help="consecutive-frame Hamming <= this counts as settled "
                         "(default 0 = auto: max(2, hamming//5))")
    ap.add_argument("--tail-eps", type=int, default=0,
                    help="emit the final frame of each similar-run (captures "
                         "sub-threshold micro-edits before a slide change) when "
                         "it differs from the anchor by more than this "
                         "(default 0 = auto: max(3, hamming//4))")
    ap.add_argument("--max-suspects", type=int, default=48,
                    help="appeal candidates (dropped-run finals beyond "
                         "dist>max(4,hamming//5) from their anchor) are "
                         "OCR-verified by mm_caption; even-spread over time, "
                         "hard cap (default 48, 0 disables)")
    args = ap.parse_args()

    if not args.video.is_file():
        print(f"[err] video not found: {args.video}", file=sys.stderr)
        return 2

    if args.out_dir.exists():
        # Only clear a directory that is actually a frames directory. Passing
        # the RUN dir (e.g. --out-dir runs/lecture instead of runs/lecture/frames)
        # is an easy slip, and an unconditional rmtree there silently destroys
        # subtitles.json, knowledge.*, cards.* — hours of ASR and LLM work — and
        # then crashes, leaving nothing at all. Refuse instead.
        existing = list(args.out_dir.iterdir())
        foreign = [p for p in existing
                   if not (p.is_file() and (p.name == "frames.json"
                                            or p.name.startswith(("frame_", "suspect_"))))]
        if foreign:
            names = ", ".join(sorted(p.name for p in foreign)[:6])
            print(f"[err] refusing to clear {args.out_dir}: it holds non-frame "
                  f"files ({names}{'...' if len(foreign) > 6 else ''}).\n"
                  f"      Point --out-dir at a frames subdirectory, e.g. "
                  f"{args.out_dir / 'frames'}.", file=sys.stderr)
            return 2
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    duration = ffprobe_duration(args.video)

    if args.mode == "dedup":
        suspects: list[dict] = []
        recs = extract_dedup(args.video, args.out_dir, args.dedup_fps,
                             args.dedup_hamming, args.max_frames,
                             hash_size=args.hash_size, hash_mode=args.hash_mode,
                             settle_window=args.settle_window,
                             settle_eps=args.settle_eps,
                             tail_eps=args.tail_eps,
                             suspects_out=suspects, duration=duration)
        nbits = args.hash_size * args.hash_size * (2 if args.hash_mode == "dual" else 1)
        print(f"[ok] extracted {len(recs)} dedup frames "
              f"(fps={args.dedup_fps}, {args.hash_mode} hamming>"
              f"{args.dedup_hamming} of {nbits} bits, settle<={args.settle_window}s, "
              f"cap={args.max_frames}) -> {args.out_dir}", file=sys.stderr)
        # bound the appeal cost: even-spread over time, hard cap
        if args.max_suspects <= 0:
            sel = []
        else:
            sel_t = cap_by_time([s["t"] for s in suspects], args.max_suspects)
            sel = [s for s in suspects if s["t"] in sel_t]
        # Do not let a retry move an appeal past its slide or onto an
        # already emitted frame. The original anchor may have been capped.
        previous = -1.0
        for n, s in enumerate(sel, 1):
            jpg = args.out_dir / f"suspect_{n:03d}.jpg"
            lower, upper = -1.0, duration
            for frame in recs:
                if frame.get("requested_t", frame["t"]) >= s["t"]:
                    upper = frame["t"]
                    break
                lower = frame["t"]
            if lower < 0:
                # No retained anchor precedes this candidate. Preserve the
                # original lower bound rather than using a negative timestamp.
                lower = s["anchor_t"]
            if _extract_jpg_settled(args.video, s["t"], jpg, args.dedup_fps, record=s,
                                    lower=max(lower, previous), upper=upper):
                s["file"] = str(jpg)
                s["anchor_t"] = lower
                previous = s["t"]
        sel = [s for s in sel if "file" in s]
        if sel:
            print(f"[ok] {len(sel)} appeal candidates (dropped-run finals, "
                  f"dist>{max(4, args.dedup_hamming // 5)}, cap="
                  f"{args.max_suspects}) -> mm_caption will OCR-verify",
                  file=sys.stderr)
    else:
        recs = extract_interval(args.video, args.out_dir, args.interval, args.fps,
                                duration=duration)
        sel = []
        print(f"[ok] extracted {len(recs)} frames -> {args.out_dir}", file=sys.stderr)

    manifest = args.out_dir / "frames.json"
    manifest.write_text(json.dumps(
        {"video": str(args.video.resolve()),
         "duration": duration,
         "mode": args.mode,
         "interval": args.interval, "fps": args.fps,
         "dedup_fps": args.dedup_fps, "dedup_hamming": args.dedup_hamming,
         "hash_size": args.hash_size, "hash_mode": args.hash_mode,
         "settle_window": args.settle_window,
         "max_frames": args.max_frames,
         "count": len(recs), "frames": recs,
         "suspects": sel},
        ensure_ascii=False, indent=2,
    ))
    print(f"[ok] manifest -> {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
