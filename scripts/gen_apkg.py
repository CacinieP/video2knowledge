#!/usr/bin/env python3
"""gen_apkg.py — STEP 2.3: convert cards.csv (from build_knowledge.py) into an
Anki .apkg deck using genanki.

Card model fields: question (front), answer (back), tags, timestamp, source.
Run scripts/setup_models.sh first to install genanki into the venv.

Usage:
    python3 gen_apkg.py --csv out/cards.csv --out out/cards.apkg --deck "视频知识卡"
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

try:
    import genanki
except ImportError:
    print("[err] genanki not installed. Run scripts/setup_models.sh (or "
          "pip install genanki).", file=sys.stderr)
    sys.exit(3)

# Deterministic IDs so reruns are stable (genanki wants unique-but-fixed IDs).
MODEL_ID = 1830540287

MODEL = genanki.Model(
    model_id=MODEL_ID,
    name="Video2Knowledge Card",
    fields=[
        {"name": "Question"},
        {"name": "Answer"},
        {"name": "Tags"},
        {"name": "Timestamp"},
        {"name": "Source"},
    ],
    templates=[{
        "name": "Card 1",
        "qfmt": '<div class="q">{{Question}}</div>'
                '<div class="ts">{{Timestamp}}</div>',
        "afmt": '{{FrontSide}}<hr id="answer"><div class="a">{{Answer}}</div>'
                 '<div class="src">{{Source}}</div>',
    }],
    css=(
        ".card{font-family:-apple-system,'PingFang SC',sans-serif;"
        "text-align:center;color:#1f2328;font-size:18px}"
        ".q{font-weight:600}.ts{color:#0a7;font-size:13px;margin-top:6px}"
        ".a{text-align:left;line-height:1.6}.src{color:#888;font-size:12px;margin-top:10px}"
    ),
)


def deck_for(name: str) -> genanki.Deck:
    # Stable deck id derived from name so the same deck name maps to the same id.
    did = int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "big") % (2**31 - 1) + 1
    return genanki.Deck(deck_id=did, name=name)


def note_guid(deck_name: str, row: dict, source_id: str = "") -> str:
    """Stable across row insertion/reordering and answer edits, source-scoped."""
    identity = [deck_name, source_id or row.get("source", ""), row.get("timestamp", ""),
                row.get("question", "").strip()]
    return genanki.guid_for(json.dumps(identity, ensure_ascii=False))


def main() -> int:
    ap = argparse.ArgumentParser(description="cards.csv -> Anki .apkg")
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--deck", default="视频知识卡")
    ap.add_argument("--source-id", default="",
                    help="stable video/course identity; defaults to the absolute "
                         "CSV path. Set explicitly when moving exports between machines.")
    args = ap.parse_args()

    if not args.csv.is_file():
        print(f"[err] csv not found: {args.csv}", file=sys.stderr)
        return 2

    deck = deck_for(args.deck)
    # A knowledge-only rebuild can flag an answer while a previous cards.csv
    # still exists. Never use saved row positions after a CSV reorder/edit.
    review = args.csv.with_name("math_review.json")
    held = set()
    if args.csv.name == "cards.csv" and review.is_file():
        data = json.loads(review.read_text(encoding="utf-8"))
        held = {(c["question"], c["answer"]) for c in data.get("blocked_cards", [])}
    n = 0
    with args.csv.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if ((row.get("question") or "").strip(), (row.get("answer") or "").strip()) in held:
                print(f"[warn] withheld pending math review at CSV line {reader.line_num}",
                      file=sys.stderr)
                continue
            # `tags` is both a field (kept for the CSV round-trip) and a real Anki
            # tag, so a marking like 待核对 is visible in the browser instead of
            # being invisible inside a field the card template never shows.
            raw_tags = (row.get("tags") or "").strip()
            note = genanki.Note(
                model=MODEL,
                fields=[row.get("question", ""), row.get("answer", ""),
                        raw_tags, row.get("timestamp", ""),
                        row.get("source", "")],
                tags=[t for t in re.split(r"[,，;\s]+", raw_tags) if t],
                guid=note_guid(args.deck, row, args.source_id or str(args.csv.resolve())),
            )
            deck.add_note(note)
            n += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pkg = genanki.Package(deck)
    pkg.write_to_file(str(args.out))
    print(f"[ok] {n} notes -> {args.out} (deck: {args.deck!r})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
