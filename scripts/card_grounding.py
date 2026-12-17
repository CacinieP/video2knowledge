#!/usr/bin/env python3
"""Card diagnostics for a built corpus: is each card grounded, is its maths right?

These probes are **diagnostics**; this script always exits 0. It is not a gate:
the grounding score is penalised by legitimate formula answers, and arithmetic
can only be checked where the model wrote the expression out.

1. Grounding. Numbers with >=2 digits in the ANSWER should appear in the episode's
   transcript or on-screen OCR, and the answer's CJK bigrams should mostly appear
   there too. Measured on 组合数学 (669 cards): 12 (1.8%) carried numbers absent
   from the source, and inspection showed most were *derived* by the model
   (4x24=96, 3x3x3=27, 8+3=11) — legitimate Q&A behaviour, not fabrication.

2. Arithmetic. An explicit `a x b x c = d` claim is evaluated with a tiny AST
   walker (no eval) and compared. That is the only part of "is the card correct"
   decidable mechanically — and only where the expression is written out. A claim
   like "斐波那契第 50 个月 = 8462" has no expression, so it passes here even
   though it is wrong. Do not read this as coverage of correctness.

3. Cross-source discrepancies appear separately in math_conflicts. They need
   review against the board, even when the first two probes return nothing.

Usage
    python3 card_grounding.py <corpus-root> [report.json]
"""
from __future__ import annotations

import ast
import csv
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

NUM = re.compile(r"\d[\d,，.]*\d|\d")
CJK = re.compile(r"[\u4e00-\u9fff]+")
LAT = re.compile(r"[A-Za-z]{3,}")
STOP_BIGRAMS = {"我们", "这个", "那个", "可以", "就是", "然后", "所以", "因为",
                "如果", "这样", "那么", "一个", "不是", "没有", "什么"}

# `3 x 3 x 3 = 27`, `4+24=28`, `(1+2)*3 = 9`. An `x` counts as multiplication only
# between two digits, so a variable is never read as a times sign.
EXPR = re.compile(
    r"((?:\d[\d,]*(?:\.\d+)?\s*(?:[×xX*＋+\-−/÷]\s*)?)+)"      # greedy: take the
    r"\s*[=＝]\s*(\d+(?:,\d{3})*(?:\.\d+)?)")                    # whole left side
    # Group 2 accepts commas only as thousands separators, so "…=6,1+1+4+9=15"
    # (two claims separated by a full-width comma) yields 6 and leaves the second
    # claim intact instead of reading 61.


def norm_numbers(text: str) -> set[str]:
    """Digit groups of >=2 digits, normalised (1,000 and １０５ both count)."""
    out = set()
    for m in NUM.findall(unicodedata.normalize("NFKC", text or "")):
        digits = re.sub(r"[^\d.]", "", m).rstrip(".")
        if digits and len(digits.replace(".", "")) >= 2:
            out.add(digits)
    return out


def bigrams(text: str) -> set[str]:
    """CJK bigrams, minus the filler ones every Chinese sentence contains."""
    grams = set()
    for run in CJK.findall(text or ""):
        for i in range(len(run) - 1):
            g = run[i:i + 2]
            if g not in STOP_BIGRAMS:
                grams.add(g)
    return grams


def _clean_number(s: str) -> str:
    """Strip thousands separators, but stop at a comma that is a list separator.

    "1+1+4=6，1+1+4+9=15" is two claims; the first value is 6, not 61. Only a
    comma followed by exactly three digits is a thousands separator.
    """
    s = s.strip()
    if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", s):
        return s.replace(",", "")
    return s.split(",")[0].replace(",", "")


def _normalize_expr(expr: str) -> str:
    s = unicodedata.normalize("NFKC", expr).replace(" ", "")
    # Only a comma followed by exactly three digits is a thousands separator;
    # anything else makes the whitelist below reject the expression, which is the
    # right outcome for "1,2+3" (a list, not arithmetic).
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = re.sub(r"(?<=\d)[xX](?=\d)", "*", s)
    return (s.replace("×", "*").replace("÷", "/").replace("＋", "+")
             .replace("−", "-").replace("—", "-"))


def _eval_ast(node: ast.AST) -> float:
    """Evaluate +,-,*,/,**,parens over numeric constants. No names, no calls."""
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _eval_ast(node.operand)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp):
        a, b = _eval_ast(node.left), _eval_ast(node.right)
        op = node.op
        if isinstance(op, ast.Add):
            return a + b
        if isinstance(op, ast.Sub):
            return a - b
        if isinstance(op, ast.Mult):
            return a * b
        if isinstance(op, ast.Div):
            return a / b
        if isinstance(op, ast.Pow) and abs(b) <= 12:
            return a ** b
    raise ValueError("unsupported expression")


def check_arithmetic(text: str) -> list[tuple[str, float, float]]:
    """Explicit `expr = value` claims in `text` whose stated value is wrong."""
    bad = []
    for m in EXPR.finditer(unicodedata.normalize("NFKC", text or "")):
        expr = _normalize_expr(m.group(1))
        if not re.fullmatch(r"[\d+\-*/().]+", expr) or not re.search(r"[+\-*/]", expr):
            continue
        try:
            actual = _eval_ast(ast.parse(expr, mode="eval"))
            want = float(_clean_number(m.group(2)))
        except (SyntaxError, ValueError, ZeroDivisionError):
            continue
        if abs(actual - want) > max(1e-6, abs(want) * 1e-6):
            bad.append((f"{expr} = {_clean_number(m.group(2))}", want, actual))
    return bad


def audit_artifacts(directory: Path, segments: list, captions: list,
                    knowledge: str, pairs: list) -> dict:
    """Recheck legacy documents and cards, even without a build-time report."""
    from build_knowledge import _parse_qa_rows
    from math_evidence import audit_math

    # The independent OCR appendix is evidence, never a second model claim.
    for heading in ("## 未匹配旁白的画面（OCR，待核验）",
                    "## Frames without aligned narration (unverified OCR)"):
        knowledge = knowledge.split(heading, 1)[0]
    # Keep the CSV indices stable for diagnostics. Some documents were never
    # exported to CSV, or contain additional questions withheld from export.
    seen = set(map(tuple, pairs))
    extra = [row[:2] for row in _parse_qa_rows(knowledge, "") if tuple(row[:2]) not in seen]
    if not captions and (directory / "merged.json").is_file():
        try:
            merged = json.loads((directory / "merged.json").read_text(encoding="utf-8"))
            if isinstance(merged, dict) and isinstance(merged.get("visual_blocks"), list):
                captions = merged["visual_blocks"]
        except (OSError, ValueError):
            pass
    return audit_math(segments, captions, knowledge, pairs + extra)


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: card_grounding.py <corpus-root> [report.json]", file=sys.stderr)
        return 2
    root = Path(sys.argv[1])
    report_path = Path(sys.argv[2]) if len(sys.argv) > 2 else None

    from merge_visual import load_segments

    rows = []
    for d in sorted(root.glob("*/*/")):
        subs, caps, cards = d / "subtitles.json", d / "captions.json", d / "cards.csv"
        if not cards.is_file():
            continue
        segments = load_segments(subs) if subs.is_file() else []
        try:
            captions = load_segments(caps) if caps.is_file() else []
        except ValueError:
            captions = []
        src = "\n".join(s.get("text") or "" for s in segments + captions)
        src_grams = bigrams(src) | set(LAT.findall(src))
        src_nums = norm_numbers(src)
        name = f"{d.parent.name}/{d.name.split('--')[0]}"
        with cards.open(encoding="utf-8", newline="") as fh:
            pairs = [((r.get("question") or "").strip(), (r.get("answer") or "").strip())
                     for r in csv.DictReader(fh)]
        doc = d / "knowledge.md"
        knowledge = doc.read_text(encoding="utf-8") if doc.is_file() else ""
        audit = audit_artifacts(d, segments, captions, knowledge, pairs)
        for index, (q, a) in enumerate(pairs):
            if not q:
                continue
            grams = bigrams(a) | set(LAT.findall(a))
            hit = len(grams & src_grams) / len(grams) if grams else 1.0
            rows.append({
                "episode": name, "question": q, "answer": a,
                "bigram_hit": round(hit, 3),
                "ungrounded_numbers": sorted(n for n in norm_numbers(a) if n not in src_nums),
                "bad_arithmetic": check_arithmetic(f"{a} {q}"),
                "math_conflicts": [c for c in audit["conflicts"] if index in c["rows"]],
            })

    print(f"cards={len(rows)}")
    buckets = Counter(min(int(r["bigram_hit"] * 10), 10) for r in rows)
    print("bigram 命中分布: " + "  ".join(
        f"{k * 10}%:{buckets[k]}" for k in sorted(buckets)))
    num_bad = [r for r in rows if r["ungrounded_numbers"]]
    print(f"答案含源文本没有的数字: {len(num_bad)} 张（多数是模型自己算出来的）")
    arith = [r for r in rows if r["bad_arithmetic"]]
    print(f"算式可复核且算错: {len(arith)} 张")
    print(f"数学证据冲突待核验: {sum(bool(r['math_conflicts']) for r in rows)} 张")
    for r in arith[:8]:
        expr, want, actual = r["bad_arithmetic"][0]
        print(f"    {r['episode'].split('/')[-1][:24]:26} {expr}  → 实际 {actual:g}")

    if report_path:
        report_path.write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                               encoding="utf-8")
        print(f"明细 -> {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

