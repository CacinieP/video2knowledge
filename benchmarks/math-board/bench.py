"""Synthetic board-frame benchmark. Run with --help for optional backends."""
import argparse
import csv
import hashlib
import itertools
import json
import re
import subprocess
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 4
FRAMES = 40
SIZE = (768, 432)
CASES = {
    "sign": ("f(x) = +3x", "f(x) = -3x"),
    "exponent": ("f(x) = x²", "f(x) = x³"),
    "subscript": ("a₁ = 4", "a₂ = 4"),
    "relation": ("x < 3", "x > 3"),
    "fraction": ("p = 1/2", "p = 1/3"),
    "short": ("f(x) = +3x", "f(x) = -3x"),
    "nuisance": ("a₁ = 4", None),
    "blank": (None, None),
}
CONTEXT = "Derivation: fix a positive integer and consider the following case."
TOKEN = re.compile(r"[A-Za-z]+|[0-9]+|[^\s]")
ALIASES = str.maketrans({"−": "-", "≤": "<=", "≥": ">="})


def json_file(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(formula, i, variant, kind):
    brightness = 225 + (i % 5 if variant == "noise" else 0)
    image = Image.new("L", SIZE, brightness)
    draw = ImageDraw.Draw(image)
    x = 24 if variant == "clean" else 291 + i % 3
    if formula:
        draw.text((24, 48), CONTEXT, font=ImageFont.load_default(16), fill=30)
        large = ImageFont.load_default(34)
        small = ImageFont.load_default(19)
        for char in formula:
            if char in "²³₁₂":
                digit = char.translate(str.maketrans("²³₁₂", "2312"))
                draw.text((x, 158 if char in "²³" else 185), digit, font=small, fill=30)
                x += small.getlength(digit)
            else:
                draw.text((x, 164), char, font=large, fill=30)
                x += large.getlength(char)
    if variant == "noise" or kind == "nuisance":
        draw.rectangle((720 - 4 * i, 390, 726 - 4 * i, 396), fill=60)
        if kind == "nuisance" and 14 <= i < 30:
            draw.rectangle((55, 140, 125, 210), fill=brightness)
    return image


def fixtures(root, video):
    rows = []
    for variant, (kind, (before, after)) in itertools.product(("clean", "noise"), CASES.items()):
        clip = f"{variant}-{kind}"
        folder = root / "frames" / clip
        folder.mkdir(parents=True, exist_ok=True)
        end = 14 if kind == "short" else FRAMES
        for i in range(FRAMES):
            changed = bool(after) and 12 <= i < end
            formula = after if changed else before
            path = folder / f"{i:03d}.png"
            image = render(formula, i, variant, kind)
            image.save(path)
            rows.append(dict(
                frame_id=f"{clip}/{i:03d}", clip=clip, kind=kind, variant=variant,
                index=i, pts_ms=i * 250,
                media_ms=i * 250, file=str(path.relative_to(root)), sha256=sha(path),
                formula=formula, event=1 if changed else (2 if after and i >= end else (0 if before else None)),
                start_ms=3000 if changed else (end * 250 if after and i >= end else 0),
            ))
        if video:
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-framerate", str(FPS),
                "-i", str(folder / "%03d.png"), "-c:v", "ffv1", "-pix_fmt", "gray",
                str(root / f"{clip}.mkv"),
            ], check=True)
    json_file(root / "manifest.json", rows)
    # Capture order revisits source 2s and 3s after the first segment, at 2x.
    capture = []
    for clip, group in itertools.groupby(rows, key=lambda row: row["clip"]):
        group = list(group)
        for part, indices, offset_ms, speed in ((1, range(24), 0, 1), (2, range(8, 16), 6000, 2)):
            for k, idx in enumerate(indices):
                row = group[idx]
                capture.append(dict(
                    courseId=clip, part=part, id=f"{clip}/{part}/{k}", frame_id=row["frame_id"],
                    elapsed=k / FPS / speed, seconds=k / FPS, mediaTime=row["pts_ms"] / 1000,
                    captureOffset=offset_ms / 1000, speed=speed,
                ))
    json_file(root / "capture_fixture.json", capture)
    return rows


def read_ocr(root, rows, mode, external):
    if external:
        data = json.loads(external.read_text(encoding="utf-8"))
        if set(data) != {row["frame_id"] for row in rows} or not all(
            isinstance(value, str) for value in data.values()
        ):
            raise ValueError("OCR JSON must map every manifest frame_id to one string")
        return data
    result = {}
    for row in rows:
        formula = row["formula"]
        if mode == "tesseract":
            value = subprocess.run([
                "tesseract", str(root / row["file"]), "stdout", "-l", "eng", "--psm", "11",
            ], check=True, capture_output=True, text=True).stdout.strip()
        else:
            value = f"{CONTEXT}\n{formula}" if formula else ""
            if mode == "corrupt" and row["event"] == 1 and row["kind"] in {"sign", "exponent", "subscript", "short"}:
                value = f"{CONTEXT}\n{CASES[row['kind']][0]}"
            if mode == "corrupt" and row["kind"] == "blank" and row["index"] == 16:
                value = "P² = 81 / (262500 / 99)"
        result[row["frame_id"]] = value
    return result


def norm(text):
    return "".join(text.split()).casefold()


def tokens(text):
    return TOKEN.findall(text.translate(ALIASES))


def dhash(image):
    pixels = np.asarray(image.resize((9, 8), Image.Resampling.BOX))
    return pixels[:, 1:] > pixels[:, :-1]


def choose(method, anchor, item, threshold):
    if anchor is None:
        return True
    a_hash, a_image, a_text = anchor
    b_hash, b_image, b_text = item
    if method == "global":
        return np.count_nonzero(a_hash != b_hash) > threshold
    if method == "local":
        changed = np.abs(a_image - b_image) > 25
        counts = changed.reshape(9, 48, 16, 48).sum(axis=(1, 3))
        return counts.max() >= threshold
    if method == "similarity":
        return SequenceMatcher(None, norm(a_text), norm(b_text)).ratio() < threshold
    if method == "symbols":
        return tokens(a_text) != tokens(b_text)
    return True


def measure(root, rows, ocr, step, phase):
    observations = []
    by_clip = defaultdict(list)
    for row in rows:
        path = root / row["file"]
        with Image.open(path) as image:
            item = (dhash(image), np.asarray(image, dtype=np.int16), ocr[row["frame_id"]])
        by_clip[row["clip"]].append((row, item))
    methods = [("all", 0), ("similarity", .9), ("symbols", 0)]
    methods += [("global", n) for n in (0, 2, 5, 10)]
    methods += [("local", n) for n in (8, 16, 32, 64, 128)]
    for method, threshold in methods:
        for group in by_clip.values():
            anchor = None
            for row, item in group:
                sampled = row["index"] % step == phase
                post = method in {"similarity", "symbols"}
                # Ignore empty OCR in post-gates, and keep the previous accepted anchor.
                kept = sampled and (not post or bool(item[2].strip())) and choose(
                    method, anchor, item, threshold
                )
                if kept:
                    anchor = item
                recognized = bool(row["formula"]) and any(
                    tokens(line) == tokens(row["formula"]) for line in item[2].splitlines()
                )
                resolved = kept and sha(root / row["file"]) == row["sha256"] and (
                    row["pts_ms"] == row["index"] * 1000 // FPS
                )
                observations.append(dict(
                    **row, method=method, threshold=threshold, sampled=sampled, kept=kept,
                    ocr_attempts=int(sampled if post else kept),
                    recognized=recognized, resolved=resolved,
                    blank_nonempty=bool(kept and row["kind"] == "blank" and item[2].strip()),
                ))
    return observations


def summary(log):
    metrics = []
    for (mode, threshold), group in itertools.groupby(log, key=lambda r: (r["method"], r["threshold"])):
        group = list(group)
        events = {(r["clip"], r["event"]) for r in group if r["event"] is not None}
        changed = {event for event in events if event[1] == 1}
        key = lambda r: (r["clip"], r["event"])
        kept = {key(r) for r in group if r["kept"]}
        recog = {key(r) for r in group if r["kept"] and r["recognized"]}
        sampled = {key(r) for r in group if r["sampled"]}
        retained = [r for r in group if r["kept"]]
        delays = []
        for event in sorted(kept & changed):
            delays.append(min(r["pts_ms"] - r["start_ms"] for r in retained if key(r) == event))
        nuisance_counts = defaultdict(int)
        for row in retained:
            if row["kind"] == "nuisance":
                nuisance_counts[row["clip"]] += 1
        nuisance_repeats = sum(count - 1 for count in nuisance_counts.values())
        metrics.append(dict(
            method=mode, threshold=threshold, input_frames=len(group),
            sampled_frames=sum(r["sampled"] for r in group),
            all_events=len(events), events_kept=len(events & kept),
            changed=len(changed), changed_sampled=len(changed & sampled),
            changed_kept=len(kept & changed), changed_recognized=len(recog & changed),
            pairs_kept=sum((clip, 0) in kept and (clip, 1) in kept for clip, _ in changed),
            pairs_recognized=sum((clip, 0) in recog and (clip, 1) in recog for clip, _ in changed),
            ocr_attempts=sum(r["ocr_attempts"] for r in group), kept=len(retained),
            source_resolved=sum(r["resolved"] for r in retained),
            max_change_delay_ms=max(delays, default=None),
            nuisance_repeats=nuisance_repeats, blank_nonempty=sum(r["blank_nonempty"] for r in group),
            missed_changes=sorted(clip for clip, _ in changed - kept),
        ))
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--ocr", choices=("perfect", "corrupt", "tesseract"), default="perfect")
    ap.add_argument("--ocr-json", type=Path, help="External frame_id -> raw OCR text")
    ap.add_argument("--video", action="store_true", help="Encode each clip with ffmpeg/FFV1")
    ap.add_argument("--step", type=int, default=1, help="Sample every N source frames")
    ap.add_argument("--phase", type=int, default=0)
    args = ap.parse_args()
    if args.step < 1 or not 0 <= args.phase < args.step:
        ap.error("require 0 <= phase < step")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = fixtures(args.out, args.video)
    data = read_ocr(args.out, rows, args.ocr, args.ocr_json)
    log = measure(args.out, rows, data, args.step, args.phase)
    report = summary(log)
    json_file(args.out / "ocr.json", data)
    json_file(args.out / "summary.json", report)
    json_file(args.out / "config.json", dict(
        fps=FPS, step=args.step, phase=args.phase, ocr="external" if args.ocr_json else args.ocr,
    ))
    with (args.out / "decisions.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)
    print("method threshold changed(kept/sampled/total) recognized OCR kept resolved")
    for r in report:
        print(r["method"], r["threshold"], f"{r['changed_kept']}/{r['changed_sampled']}/{r['changed']}",
              r["changed_recognized"], r["ocr_attempts"], r["kept"], r["source_resolved"])


if __name__ == "__main__":
    main()
