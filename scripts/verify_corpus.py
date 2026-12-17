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

Exit code 0 = every hard check passed, 1 = at least one failed. Episodes
without a usable duration are listed in unverified_duration: the upper bound
could not be checked, but negative or inverted intervals still fail.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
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

TIME_CHECKS = [
    ("语音字幕区间无效或越界", "subtitle_interval"),
    ("视觉字幕区间无效或越界", "caption_interval"),
    ("知识稿时间引用无效或越界", "knowledge_timestamp"),
]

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
    *TIME_CHECKS,
]

BARE_LONG_DECIMAL = re.compile(r"^\s*-\s*\[\d\d:\d\d\]\s*\d+\.\d{6,}\s*$")
# fmt_mmss uses unbounded total minutes. Some models instead emit H:MM:SS.
TIMESTAMP = re.compile(r"\[(-?)(?:(\d+):)?(\d+):(\d{2})\]")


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


def check_intervals(data, filename: str, duration: float | None) -> tuple[list, list[dict]]:
    """Return the rows for existing content checks, plus one issue per bad row."""
    rows = data.get("segments", data.get("captions")) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        return [], [{"file": filename, "reason": "invalid_segment_list"}]
    issues = []
    for index, row in enumerate(rows, 1):
        start = finite_seconds(row.get("start")) if isinstance(row, dict) else None
        end = finite_seconds(row.get("end")) if isinstance(row, dict) else None
        if start is None or end is None or not 0 <= start < end:
            reason = "invalid_interval"
        elif duration is not None and end > duration:
            reason = "past_end"
        else:
            continue
        issues.append({"file": filename, "index": index, "start": start,
                       "end": end, "reason": reason})
    return rows, issues


def check_references(knowledge: str, duration: float | None) -> tuple[int, list[dict]]:
    """Point references must seek to a frame before EOF, even inline in prose."""
    count, issues = 0, []
    for line_no, line in enumerate(knowledge.splitlines(), 1):
        for match in TIMESTAMP.finditer(line):
            count += 1
            sign, hours, minutes, seconds = match.groups()
            m, s = int(minutes), int(seconds)
            t = int(hours or 0) * 3600 + m * 60 + s
            if sign or s >= 60 or (hours and m >= 60):
                reason = "invalid_timestamp"
            elif duration is not None and t >= duration:
                reason = "past_end"
            else:
                continue
            issues.append({"file": "knowledge.md", "line": line_no, "column": match.start() + 1,
                           "timestamp": match[0], "seconds": -t if sign else t, "reason": reason})
    return count, issues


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
    timing = {}
    unverified_duration = []
    stats = {"episodes": len(eps), "done": 0, "cards": 0, "segs": 0,
             "nodes": 0, "nodes_with_pic": 0, "bullets": 0, "visual_lines": 0,
             "empty_visual_sections": 0, "knowledge_timestamps": 0,
             "invalid_knowledge_timestamps": 0}

    for d in eps:
        name = f"{d.parent.name}/{d.name.split('--')[0]}"
        stats["done"] += int((d / ".done").is_file())
        km_f, notes_f, caps_f = d / "knowledge.md", d / "notes.md", d / "captions.json"
        knowledge = km_f.read_text(encoding="utf-8", errors="ignore") if km_f.is_file() else ""
        notes = notes_f.read_text(encoding="utf-8", errors="ignore") if notes_f.is_file() else ""

        episode = d.relative_to(root).as_posix()
        subtitles = read_json(d / "subtitles.json")
        duration, source = media_duration(d, subtitles)
        if duration is None:
            unverified_duration.append(episode)
        segments, sub_errors = check_intervals(subtitles, "subtitles.json", duration)
        caps, cap_errors = check_intervals(
            read_json(caps_f) if caps_f.is_file() else [], "captions.json", duration)
        count, ref_errors = check_references(knowledge, duration)
        stats["segs"] += len(segments)
        stats["knowledge_timestamps"] += count
        stats["invalid_knowledge_timestamps"] += len(ref_errors)
        timing[episode] = {"duration": duration, "duration_source": source,
                           "knowledge_timestamps": count,
                           "issues": sub_errors + cap_errors + ref_errors}
        for key, errors in (("subtitle_interval", sub_errors), ("caption_interval", cap_errors),
                            ("knowledge_timestamp", ref_errors)):
            if errors:
                fails[key].append(name)
        if any(s in c["text"] for c in caps
               if isinstance(c, dict) and isinstance(c.get("text"), str)
               for s in spec["skeleton"]):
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

    print(f"episodes={stats['done']}/{stats['episodes']} "
          f"cards={stats['cards']} segs={stats['segs']} "
          f"nodes={stats['nodes']} bullets={stats['bullets']} "
          f"visual_lines={stats['visual_lines']}")
    print(f"节点带画面描述: {stats['nodes_with_pic']}/{stats['nodes']}")
    print(f"知识稿时间引用: {stats['knowledge_timestamps']} 处，"
          f"无效或越界 {stats['invalid_knowledge_timestamps']} 处")
    if unverified_duration:
        print(f"[未核验] 缺少有效媒体时长，无法检查时间上界: {len(unverified_duration)} 集")
        for episode in unverified_duration[:5]:
            print(f"        - {episode}")
    failed = 0
    for label, key in HARD:
        hit = fails[key]
        status = "FAIL" if hit else "PASS"
        if not hit and unverified_duration and (label, key) in TIME_CHECKS:
            print(f"[上界未完全核验] {label}: 已检查部分未发现异常")
        else:
            print(f"[{status}] {label}: {len(hit)} 集")
        for n in hit[:5]:
            print(f"        - {n}")
        failed += bool(hit)
    suffix = "（部分时间上界未核验）" if unverified_duration else ""
    print(f"\n结论: {'PASS' if not failed else f'{failed} 项未通过'}{suffix}")

    if report_path:
        report_path.write_text(json.dumps(
            {"stats": stats, "fails": fails, "passed": not failed,
             "timing": timing, "unverified_duration": unverified_duration},
            ensure_ascii=False, indent=2), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

