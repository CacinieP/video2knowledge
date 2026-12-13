#!/usr/bin/env python3
"""Acceptance gate for a built corpus: check it against the defects it can prove.

Every check here corresponds to a defect that actually shipped in a real build
(the 组合数学 / Tsinghua library), so "PASS" means "the rebuilt artifacts do not
contain that defect" — not "the output looks nice". Anything that cannot be
decided mechanically (is this summary faithful to the lecture?) is deliberately
left out and must be eyeballed.

Usage
    python3 verify_corpus.py <corpus-root> [report.json]
    python3 verify_corpus.py <corpus-root> --spec my-corpus.json
    python3 verify_corpus.py --list-defaults

The defaults are the baseline measured on the 组合数学 course; another course
with a different language or subject needs its own spec, otherwise the word
lists below either miss everything or flag legitimate content. A spec is JSON
with any subset of the keys printed by `--list-defaults`.

Exit code 0 = every hard check passed, 1 = at least one failed.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

DEFAULTS = {
    # Words a frame-description prompt leaked into the text on a mathematics
    # course because the prompt was written for a piano course.
    "domain_leak": ["乐谱", "音名", "和弦", "拍号"],
    # The prompt's own menu, transcribed as if it were slide content.
    "prompt_menu": ["演示的器材或操作步骤", "屏幕文字、字幕、界面上的教学提示",
                    "乐谱/板书/公式/图表上的具体内容"],
    # Field labels the model echoed instead of filling ("## [01:29] 小标题：…").
    "label_prefix": ["小标题：", "大标题：", "标题："],
    # Worked examples that shipped as if the lecturer had said them.
    "example_leak": ["合理估计不等于不准确", "完整/中立/准确",
                     "协作是成就伟业", "这段话的核心观点"],
    # Placeholder table rows: the prompt's own skeleton, then the ones the model
    # invents for an empty table.
    "skeleton": ["| 列 | 列 |", "| --- | --- |", "| :--- | :--- |",
                 "| 行 | 列 |", "| 无文字 | 无文字 |", "| ... | ... |"],
    "degraded": "本地模型不可用",
    # merge_visual's operator annotation ("讲述与画面词面重叠极低,画面归属可能错位,
    # 供参考"). It is a tool warning, never lecture content; it leaked into the
    # prompt for 37% of segments and one card was written *about* it.
    "merge_note": ["画面归属可能错位", "词面重叠极低"],
}

HARD = [
    ("画面描述里出现域外词汇", "domain_leak"),
    ("画面描述里出现提示词菜单原文", "prompt_menu"),
    ("节点标题带字段名", "label_prefix"),
    ("知识文档里出现示例原句", "example_leak"),
    ("知识文档是降级占位内容", "degraded"),
    ("OCR 里出现占位表骨架 / 模型自造表头", "skeleton"),
    ("要点速览同一句换个时间戳重复", "bullet_dup"),
    ("画面要点里出现裸长小数（数字解码环）", "decimal_noise"),
    ("知识/卡片里出现工具告警文字（画面归属…）", "merge_note"),
]

BARE_LONG_DECIMAL = re.compile(r"^\s*-\s*\[\d\d:\d\d\]\s*\d+\.\d{6,}\s*$")


def load_spec(path: str | None) -> dict:
    """Defaults, optionally overridden by a JSON spec (unknown keys rejected)."""
    spec = {k: (list(v) if isinstance(v, list) else v) for k, v in DEFAULTS.items()}
    if path:
        override = json.loads(Path(path).read_text(encoding="utf-8"))
        unknown = set(override) - set(DEFAULTS)
        if unknown:
            raise SystemExit(f"[err] spec has unknown keys: {sorted(unknown)}")
        spec.update(override)
    return spec


def bullets_of(knowledge: str) -> list[str]:
    out, on = [], False
    for ln in knowledge.splitlines():
        if ln.startswith("## 要点速览"):
            on = True
            continue
        if on:
            if ln.startswith("## "):
                break
            if ln.startswith("- "):
                out.append(ln)
    return out


def dup_bullets(bullets: list[str]) -> int:
    seen, dup = set(), 0
    for b in bullets:
        key = re.sub(r"\s+", "", re.sub(r"\[\d{1,2}:\d{2}(?::\d{2})?\]", "", b))
        if key in seen:
            dup += 1
        seen.add(key)
    return dup


def main() -> int:
    argv = sys.argv[1:]
    if "--list-defaults" in argv:
        print(json.dumps(DEFAULTS, ensure_ascii=False, indent=2))
        return 0
    spec_arg = None
    rest: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == "--spec" and i + 1 < len(argv):
            spec_arg = argv[i + 1]
            i += 2
            continue
        rest.append(argv[i])
        i += 1
    if not rest:
        print("usage: verify_corpus.py <corpus-root> [report.json] [--spec file]",
              file=sys.stderr)
        return 2
    root = Path(rest[0])
    report_path = Path(rest[1]) if len(rest) > 1 else None
    spec = load_spec(spec_arg)

    eps = [d for d in sorted(root.glob("*/*/")) if (d / "subtitles.json").is_file()]
    if not eps:
        # An empty or wrong root must never read as "verified": 0 episodes means
        # the checks below never ran, and a green gate here would be a lie.
        print(f"[FAIL] 在 {root} 下没有找到任何一集（没有 */*/subtitles.json）")
        return 1
    fails: dict[str, list[str]] = {k: [] for _, k in HARD}
    stats = {"episodes": len(eps), "done": 0, "cards": 0, "segs": 0,
             "nodes": 0, "nodes_with_pic": 0, "bullets": 0, "visual_lines": 0,
             "empty_visual_sections": 0}

    for d in eps:
        name = f"{d.parent.name}/{d.name.split('--')[0]}"
        stats["done"] += int((d / ".done").is_file())
        km_f, notes_f, caps_f = d / "knowledge.md", d / "notes.md", d / "captions.json"
        knowledge = km_f.read_text(encoding="utf-8", errors="ignore") if km_f.is_file() else ""
        notes = notes_f.read_text(encoding="utf-8", errors="ignore") if notes_f.is_file() else ""

        if caps_f.is_file():
            try:
                caps = json.loads(caps_f.read_text(encoding="utf-8"))
            except ValueError:
                caps = []
            if any(any(s in ln for s in spec["skeleton"])
                   for c in caps for ln in (c.get("text") or "").splitlines()):
                fails["skeleton"].append(name)

        headings = [re.sub(r"^\[\d{1,2}:\d{2}(?::\d{2})?\]\s*", "", ln[3:]).strip()
                    for ln in notes.splitlines() if ln.startswith("## [")]
        stats["nodes"] += len(headings)
        stats["nodes_with_pic"] += sum(1 for ln in notes.splitlines()
                                       if ln.startswith("**画面**"))
        if any(h.startswith(tuple(spec["label_prefix"])) for h in headings):
            fails["label_prefix"].append(name)
        if any(w in notes for w in spec["domain_leak"]):
            fails["domain_leak"].append(name)
        if any(m in notes for m in spec["prompt_menu"]):
            fails["prompt_menu"].append(name)

        if spec["degraded"] in knowledge:
            fails["degraded"].append(name)
        if any(e in knowledge for e in spec["example_leak"]):
            fails["example_leak"].append(name)
        bl = bullets_of(knowledge)
        stats["bullets"] += len(bl)
        if dup_bullets(bl) > 0:
            fails["bullet_dup"].append(name)

        vis = (knowledge.split("## 画面要点", 1)[-1].split("## ", 1)[0]
               if "## 画面要点" in knowledge else "")
        n_vis = sum(1 for ln in vis.splitlines() if ln.startswith("- ["))
        stats["visual_lines"] += n_vis
        if n_vis == 0:
            stats["empty_visual_sections"] += 1
        if any(BARE_LONG_DECIMAL.match(ln) for ln in vis.splitlines()):
            fails["decimal_noise"].append(name)

        cards = d / "cards.csv"
        if cards.is_file():
            stats["cards"] += max(sum(1 for r in cards.read_text(
                encoding="utf-8", errors="ignore").splitlines() if r.strip()) - 1, 0)
        # The operator annotation must not reach the reader, in the document or
        # in a card.
        blob = knowledge
        if cards.is_file():
            blob += cards.read_text(encoding="utf-8", errors="ignore")
        if any(n in blob for n in spec["merge_note"]):
            fails["merge_note"].append(name)
        try:
            stats["segs"] += len(json.loads(
                (d / "subtitles.json").read_text(encoding="utf-8")).get("segments", []))
        except ValueError:
            pass

    print(f"episodes={stats['done']}/{stats['episodes']} "
          f"cards={stats['cards']} segs={stats['segs']} "
          f"nodes={stats['nodes']} bullets={stats['bullets']} "
          f"visual_lines={stats['visual_lines']}")
    print(f"节点带画面描述: {stats['nodes_with_pic']}/{stats['nodes']}")
    failed = 0
    for label, key in HARD:
        hit = fails[key]
        print(f"[{'PASS' if not hit else 'FAIL'}] {label}: {len(hit)} 集")
        for n in hit[:5]:
            print(f"        - {n}")
        failed += bool(hit)
    print(f"\n结论: {'PASS' if not failed else f'{failed} 项未通过'}")

    if report_path:
        report_path.write_text(json.dumps(
            {"stats": stats, "fails": fails, "passed": not failed},
            ensure_ascii=False, indent=2), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

