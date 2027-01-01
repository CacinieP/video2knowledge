#!/usr/bin/env python3
"""Offline, rebuildable SQLite FTS5 index of video2knowledge fusion outputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sqlite3
import sys
import unicodedata
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

# Keep the optional reader outside scripts/*.py: batch hashes those for ASR resume.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_knowledge import strip_degenerate_visual  # noqa: E402
from card_grounding import audit_artifacts  # noqa: E402
from media_time import finite_seconds, media_duration, read_json  # noqa: E402

VERSION = 2
TOKEN = re.compile(r"\\[A-Za-z]+|[A-Za-z]+|[0-9]+(?:\.[0-9]+)?|[^\s]")
HAN = re.compile(r"([\u3400-\u9fff\U00020000-\U0002fa1f])")


def formula_keys(text: str) -> str:
    # Preserve signs, TeX commands, letter case and superscripts through unicode61.
    text = unicodedata.normalize("NFC", text).replace("−", "-")
    # A line boundary is not a mathematical operator. Never join separate rows.
    return " linebreak ".join(" ".join("t" + token.encode().hex()
                                        for token in TOKEN.findall(line))
                              for line in text.splitlines() if line.strip())


def words(text: str) -> str:
    text = HAN.sub(r" \1 ", unicodedata.normalize("NFC", text).casefold())
    return " ".join(re.findall(r"[^\W_]+", text))


def expression(text: str, formula: str) -> str:
    terms = []
    if text:
        phrases = [words(term) for term in text.split()]
        if not phrases or not all(phrases):
            raise ValueError("text needs words or numbers. Use --formula for operators")
        terms.extend(f'body : "{phrase}"' for phrase in phrases)
    if formula:
        if len(formula.strip().splitlines()) > 1:
            raise ValueError("use one formula line per query")
        keys = formula_keys(formula)
        if not keys:
            raise ValueError("empty formula")
        terms.append(f'formula : "{keys}"')
    if not terms:
        raise ValueError("specify --text and/or --formula")
    return " AND ".join(terms)


def review_status(folder: Path, data: dict) -> str:
    doc = folder / "knowledge.md"
    text = doc.read_text(encoding="utf-8") if doc.is_file() else ""
    if "## 公式与答案待核验" in text or "## Math claims pending review" in text:
        return "pending"
    # Legacy builds have no math_review.json. Reuse the verifier's conservative
    # cross-check when a document or cards are present. Do not index their answers.
    cards = folder / "cards.csv"
    pairs = []
    if cards.is_file():
        with cards.open(encoding="utf-8-sig", newline="") as fh:
            pairs = [((r.get("question") or "").strip(), (r.get("answer") or "").strip())
                     for r in csv.DictReader(fh)]
    if text or pairs:
        audit = audit_artifacts(folder, data["segments"], data["visual_blocks"], text, pairs)
        if audit["conflicts"]:
            return "pending"
    review = folder / "math_review.json"
    if review.is_file():
        saved = json.loads(review.read_text(encoding="utf-8"))
        if isinstance(saved, dict) and isinstance(saved.get("conflicts"), list):
            return "pending" if saved["conflicts"] else "no_conflicts_reported"
    return "unknown"


def valid(row, duration) -> bool:
    if not isinstance(row, dict) or not isinstance(row.get("text"), str):
        return False
    a, b = row.get("start"), row.get("end")
    return (all(type(t) in (int, float) and math.isfinite(t) for t in (a, b))
            and 0 <= a < b and (duration is None or b <= duration))


def groups(data: dict, counts: Counter):
    """Modern fusion carries explicit indices. Never guess between repeated slides."""
    slides, speech = data["visual_blocks"], data["segments"]
    duration = data.get("duration")
    by_text = defaultdict(list)
    available = {}
    for i, row in enumerate(slides):
        if isinstance(row, dict) and isinstance(row.get("text"), str):
            by_text[row["text"]].append(i)
        if valid(row, duration):
            available[i] = {k: row[k] for k in ("start", "end", "text", "frame_file",
                                               "time_source", "_frame_sha256") if k in row}
        else:
            counts["invalid_visual"] += 1

    attached = defaultdict(list)
    narration_end = max((r["end"] for r in speech if valid(r, duration)), default=0)
    for row in speech:
        if not valid(row, duration):
            counts["invalid_narration"] += 1
            continue
        seg = {k: row[k] for k in ("start", "end", "text", "match", "note") if k in row}
        ix, raw = row.get("visual_index"), row.get("visual")
        if "visual_index" not in row and raw and row.get("match") != "none":
            candidates = by_text.get(raw, [])
            if len(candidates) == 1:
                ix = candidates[0]
                seg["link"] = "unique_ocr"
        if (type(ix) is int and ix in available and row.get("match") != "none"
                and slides[ix].get("matched") is not False
                and available[ix]["start"] < narration_end
                and (row.get("match") == "semantic-swap"
                     or (available[ix]["start"] - 2 <= (seg["start"] + seg["end"]) / 2
                         < available[ix]["end"]))
                and (raw is None or raw == available[ix]["text"])):
            attached[ix].append(seg)
        else:
            if raw or ix is not None:
                seg["link"] = "unresolved"
                counts["unresolved"] += 1
            yield None, None, [seg]
    for ix, slide in available.items():
        yield ix, slide, attached[ix]


def eligible(folder: Path) -> bool:
    batch = any((folder / f).exists() for f in ("run_manifest.json", ".asr_done"))
    return not (folder / ".failed").exists() and (not batch or (folder / ".done").is_file())


def local_path(folder: Path, path: Path) -> bool:
    """Never borrow evidence from a sibling lesson or traverse a directory link."""
    if not path.is_relative_to(folder) or path.resolve() != path:
        return False
    return all(not (parent / "merged.json").exists()
               for parent in path.parents if parent != folder and parent.is_relative_to(folder))


def source_file(folder: Path, data: dict, key: str, default: str) -> Path | None:
    raw = data.get(key)
    if not raw:
        return folder / default
    if not isinstance(raw, str):
        return None
    source = Path(raw)
    # A relative reference may be relative to the lesson or to the original CLI.
    # Do not fall back to a same-named local file when the recorded source is gone.
    candidates = {p.absolute() for p in (folder / source, source)
                  if local_path(folder, p.absolute()) and p.is_file()}
    return candidates.pop() if len(candidates) == 1 else None


def signature(folder: Path) -> str:
    """Include raw subtitle/visual inputs even when stored in a subdirectory."""
    merged = folder / "merged.json"
    data = read_json(merged)
    if not isinstance(data, dict):
        raise ValueError("invalid merged.json")
    files = {folder / name for name in (
        "merged.json", "math_review.json", "knowledge.md", "source.json",
        "frames/frames.json", "run_manifest.json", "subtitles.json",
        "asr_engine.txt", "cards.csv", "captions.json")}
    for key, default in (("asr_source", "subtitles.json"), ("visual_source", "captions.json")):
        source = source_file(folder, data, key, default)
        if source is not None:
            files.update((source, source.parent / "source.json",
                          source.parent / "frames/frames.json"))
    digest = hashlib.sha256()
    for file in sorted(files):
        if file.is_file() and local_path(folder, file):
            digest.update(file.relative_to(folder).as_posix().encode())
            digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def prepare_evidence(folder: Path, data: dict, counts: Counter) -> None:
    """Resolve once from this lesson. Keep text even when its image is unavailable."""
    visual = source_file(folder, data, "visual_source", "captions.json")
    base = visual.parent if visual else None
    duration, origin = media_duration(folder, None)
    if duration is None and base and base != folder:
        duration, origin = media_duration(base, None)
    if duration is None:
        declared = finite_seconds(data.get("duration"))
        if declared is not None and declared > 0:
            duration, origin = declared, "merged.json"
        else:
            subs = source_file(folder, data, "asr_source", "subtitles.json")
            if subs is not None:
                duration, origin = media_duration(folder, read_json(subs))
    data.update(duration=duration, duration_source=origin)
    if duration is None:
        counts["unverified_duration"] += 1

    manifest = base / "frames/frames.json" if base else None
    by_time = defaultdict(list)
    has_manifest = manifest is not None and manifest.exists()
    if has_manifest and local_path(folder, manifest):
        info = read_json(manifest)
        if isinstance(info, dict):
            for key in ("frames", "suspects"):
                for entry in info.get(key) or []:
                    if not isinstance(entry, dict) or not isinstance(entry.get("file"), str):
                        continue
                    t = finite_seconds(entry.get("t"))
                    if t is not None:
                        by_time[t].append("frames/" + Path(entry["file"]).name)

    for row in data["visual_blocks"]:
        if not valid(row, duration):
            continue
        row.pop("_frame_sha256", None)
        name = row.pop("frame_file", None)
        names = by_time.get(row["start"], [])
        if not name and len(names) == 1:
            name = names[0]
        if (base is None or not isinstance(name, str)
                or not re.fullmatch(r"frames/(?:frame|suspect)_\d+\.jpg", name)
                or (has_manifest and names.count(name) != 1)):
            continue
        frame = base / name
        if local_path(folder, frame) and frame.is_file():
            row["frame_file"] = frame.relative_to(folder).as_posix()
            row["_frame_sha256"] = hashlib.sha256(frame.read_bytes()).hexdigest()


def lesson_rows(path: Path, root: Path, counts: Counter):
    data = read_json(path)
    if not isinstance(data, dict) or not all(isinstance(data.get(k), list)
                                             for k in ("visual_blocks", "segments")):
        raise ValueError(f"invalid fusion file: {path}")
    prepare_evidence(path.parent, data, counts)
    review = review_status(path.parent, data)
    if review == "pending":
        counts["pending_review"] += 1
    source = path.relative_to(root).as_posix()
    for ix, visual, speech in groups(data, counts):
        board = strip_degenerate_visual(visual["text"]) if visual else ""
        if not board.strip() and not any(s["text"].strip() for s in speech):
            continue
        # Prevent a phrase from spanning an OCR / speech boundary.
        fields = [board, *(seg["text"] for seg in speech)]
        # A private-use token is indexed by unicode61 but not emitted by words().
        body = " \ue000 ".join(words(s) for s in fields if s)
        payload = {"visual_index": ix, "visual": visual, "narration": speech,
                   "math_review": review, "duration": data.get("duration"),
                   "duration_source": data.get("duration_source")}
        yield body, formula_keys(board), source, json.dumps(payload, ensure_ascii=False)


def read_root(db, *, refresh=False) -> Path:
    row = db.execute("SELECT root, version FROM v2k_course").fetchone()
    if not row or not (row[1] == VERSION or (refresh and row[1] == 1)):
        raise ValueError("incompatible course snapshot, run index to refresh")
    return Path(row[0])


def build(root: Path, database: Path) -> Counter:
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("root must be the directory containing the fusion runs")
    paths = sorted(p for p in root.rglob("merged.json") if p.is_file() and not p.is_symlink())
    counts = Counter(found=len(paths), indexed=0, skipped=0, records=0)
    database.parent.mkdir(parents=True, exist_ok=True)
    new = not database.exists()
    if new:
        if not paths:
            raise ValueError("no merged.json under root")
        database.touch(mode=0o600, exist_ok=False)
    try:
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if new:
                db.execute("CREATE TABLE v2k_course(root TEXT, version INTEGER)")
                db.execute("INSERT INTO v2k_course VALUES (?,?)", (str(root), VERSION))
                db.execute("CREATE VIRTUAL TABLE docs USING fts5("
                           "body, formula, source UNINDEXED, payload UNINDEXED)")
            elif read_root(db, refresh=True) != root:
                raise ValueError("different course root, use another database")
            # Atomic snapshot: errors roll back. Deleted and failed runs disappear.
            db.execute("UPDATE v2k_course SET version=?", (VERSION,))
            db.execute("CREATE TABLE IF NOT EXISTS lessons(source TEXT PRIMARY KEY, signature TEXT)")
            db.execute("DELETE FROM docs")
            db.execute("DELETE FROM lessons")
            for path in paths:
                if not eligible(path.parent):
                    counts["skipped"] += 1
                    continue
                try:
                    stamp = signature(path.parent)
                    db.executemany("INSERT INTO docs VALUES (?,?,?,?)",
                                   lesson_rows(path, root, counts))
                    if not eligible(path.parent) or stamp != signature(path.parent):
                        raise ValueError("lesson changed while indexing, retry when stable")
                    db.execute("INSERT INTO lessons VALUES (?,?)",
                               (path.relative_to(root).as_posix(), stamp))
                except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
                    raise ValueError(f"{path}: {exc}") from exc
                counts["indexed"] += 1
            counts["records"] = db.execute("SELECT count(*) FROM docs").fetchone()[0]
    except Exception:
        if new:
            database.unlink(missing_ok=True)
        raise
    return counts


def query(database: Path, text="", formula="", limit=20, per_lesson=False):
    if limit < 1:
        raise ValueError("--limit must be positive")
    match = expression(text, formula)
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        root = read_root(db)
        sql = "SELECT source, payload FROM docs WHERE docs MATCH ? ORDER BY rank, rowid"
        seen, fresh = set(), {}
        for source, payload in db.execute(sql, (match,)):
            if per_lesson and source in seen:
                continue
            path = root / source
            if source not in fresh:
                expected = db.execute("SELECT signature FROM lessons WHERE source=?",
                                      (source,)).fetchone()
                try:
                    fresh[source] = (path.is_file() and eligible(path.parent) and expected
                                     and signature(path.parent) == expected[0])
                except (OSError, ValueError):
                    fresh[source] = False
                if not fresh[source]:
                    print(f"[stale] {source}: skipped, refresh the index", file=sys.stderr)
            if not fresh[source]:
                continue
            seen.add(source)
            hit = json.loads(payload)
            visual = hit["visual"]
            if visual and visual.get("frame_file"):
                frame = path.parent / visual["frame_file"]
                stamp = visual.pop("_frame_sha256", None)
                try:
                    intact = (local_path(path.parent, frame) and frame.is_file()
                              and hashlib.sha256(frame.read_bytes()).hexdigest() == stamp)
                except OSError:
                    intact = False
                if not intact:
                    del visual["frame_file"]
                    visual["frame_status"] = "missing_or_changed"
            yield {"source": source, **hit}
            limit -= 1
            if limit == 0:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    index = modes.add_parser("index", help="refresh a local snapshot from merged.json files")
    index.add_argument("--root", type=Path, required=True)
    search = modes.add_parser("query", help="read matching board and narration evidence as JSONL")
    for mode in (index, search):
        mode.add_argument("--db", type=Path, required=True)
    search.add_argument("--text", default="", help="space-separated terms, all required")
    search.add_argument("--formula", default="", help="case-sensitive token sequence in OCR")
    search.add_argument("--limit", type=int, default=20)
    search.add_argument("--per-lesson", action="store_true", help="best result per merged.json")
    args = parser.parse_args()
    try:
        if args.command == "index":
            print(json.dumps(build(args.root, args.db), ensure_ascii=False))
        else:
            for hit in query(args.db, args.text, args.formula, args.limit, args.per_lesson):
                print(json.dumps(hit, ensure_ascii=False))
    except (OSError, ValueError, csv.Error, sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
