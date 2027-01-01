#!/usr/bin/env python3
"""mm_caption.py — PATH 1 core: use an Ollama VLM to caption sampled video frames
into a timestamped subtitle document.

Pipeline:
    video --(ffmpeg)--> frames --(ollama /api/generate w/ image)--> per-frame caption
         --(merge by timestamp)--> SRT + structured JSON

This is the "native multimodal small model" path (<=4B VLM). It is the right choice
when the video has no usable audio track, is a slide/screen demo, or when you want
visual grounding that ASR alone cannot provide.

Usage:
    python3 mm_caption.py --video in.mp4 --out-dir out \\
        --model openbmb/minicpm-v4.7:1b --interval 2.0

Cloud (any OpenAI-compatible /chat/completions vision endpoint, bypasses
Ollama entirely):
    python3 mm_caption.py --video in.mp4 --out-dir out \\
        --api-base https://api.modelbest.cn/v1 --api-model MiniCPM-V-4.7-1B

Outputs (in --out-dir):
    captions.srt      # timestamped subtitles
    captions.json     # [{"start","end","text","frame_file"}, ...]
"""
from __future__ import annotations

import argparse
import base64
import difflib
import json
import math
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Shared shape filter: the same rule has to hold for OCR written now and for
# merged.json produced by an older run, so it lives with the knowledge builder
# rather than in this script.
from build_knowledge import strip_degenerate_visual  # noqa: E402

PROMPT = (
    "Describe what is visible in this single video frame in concise Chinese "
    "(<=40 chars). Focus on key objects, on-screen text, actions, and any "
    "slides/diagrams. Do NOT show your reasoning chain. Output the caption ONLY, "
    "no preamble, no thinking tags, no English."
)

# OCR prompt: full-fidelity transcription of on-screen text/tables/formulas.
# Used when the video is a slide/PPT/screencast and ASR cannot capture the visual
# content (tables, charts, formulas, examples). Keeps Markdown table formatting and
# newlines (the default caption prompt collapses them and caps at 40 chars).
#
# Anti-pollution: the prompt deliberately avoids listing "title/body/list/table..."
# as a menu, because small VLMs echo that menu back as content. Instead it states
# the single goal (verbatim transcription) and the few format rules.
#
# The same rule applies to *format examples*: this prompt used to say
# "表格用 Markdown 格式（| 列 | 列 |）", and the model copied that literal
# skeleton onto frame after frame — the header appeared in 96/96 videos of the
# 组合数学 library and 5.7% of all OCR lines were pure `| 列 | 列 |` /
# `| --- | --- |` rows. A concrete example in the prompt is content to a 1B
# model, so the table requirement is now stated without one, and the empty case
# gets an explicit answer ("无文字") instead of an invitation to invent a table.
PROMPT_OCR = (
    "请逐字转写这张图片画面里所有可见的文字、数字和表格，原样输出，不要做任何总结、"
    "解释或补充。表格用 Markdown 保留行列结构，其余按原文换行。"
    "只输出转写内容本身，不要复述本指令。"
    "画面里没有可读文字时，只输出“无文字”三个字。"
)

# Answers a compliant model may give for a frame with nothing to read live in
# build_knowledge.OCR_NO_TEXT: the filter there strips them line by line, so a
# frame that is only a sentinel ends up empty and gets dropped.


def http_json(url: str, payload: dict, timeout: int = 420,
              retries: int = 1) -> dict:
    data = json.dumps({**payload, "keep_alive": -1}).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"},
    )
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except (urllib.error.URLError, TimeoutError, OSError):
            # a wedged/slow llama-server window must cost a retry, not the
            # whole video: measured frame-1 OCR under contention is ~160s,
            # so the old 180s no-retry bound killed multi-hour runs
            if attempt == retries:
                raise
            time.sleep(30)


def ping(host: str, model: str | None = None) -> None:
    try:
        # GET /api/tags (POST is not allowed on this endpoint -> 405)
        with urllib.request.urlopen(f"{host}/api/tags", timeout=10) as r:
            tags = json.loads(r.read().decode())
    except (urllib.error.URLError, OSError) as e:
        print(f"[err] cannot reach ollama at {host} ({e}). "
              f"Start it with: ollama serve", file=sys.stderr)
        sys.exit(2)
    if model:
        # fail BEFORE frame extraction, not on frame 1 of N with HTTP 404:
        # ollama returns 404 per generate call for a tag it has not pulled,
        # which used to surface only after the (slow) sampling pass. Compare
        # namespace-free so "minicpm-v4.7" also matches "openbmb/...:latest".
        def _short(name: str) -> str:
            return name.removesuffix(":latest").split("/")[-1]

        have = {_short(m.get("name", "")) for m in tags.get("models", [])}
        if _short(model) not in have:
            print(f"[err] ollama at {host} has no model '{model}' — server is "
                  f"up but the tag was never pulled. Fix with: "
                  f"ollama pull {model}", file=sys.stderr)
            sys.exit(2)


# --- OpenAI-compatible cloud VLM (optional) -----------------------------------
# Same contract as build_knowledge/build_notes: when an /chat/completions
# endpoint is configured, every frame caption/OCR goes there instead of local
# Ollama, so Path 1 (silent videos, slide OCR) works on hosts with no GPU.

_CLOUD = {"api_base": None, "api_model": None, "api_key": None}


def configure_cloud(api_base: str | None, api_model: str | None,
                    api_key_env: str | None, api_key: str | None = None) -> None:
    """Route caption_frame() to an OpenAI-compatible multimodal endpoint.

    Works with any /chat/completions provider that accepts image_url parts
    (ModelBest MiniCPM-V-4.7-1B, Qwen-VL, GPT-4o, ...).
    """
    if not api_base:
        return
    key = api_key or os.environ.get(api_key_env or "OPENAI_API_KEY", "")
    if not key:
        env_name = api_key_env or "OPENAI_API_KEY"
        raise SystemExit(
            f"[err] --api-base needs API key via --api-key or env var '{env_name}'. "
            f"export {env_name}=... before running.")
    model = api_model or "MiniCPM-V-4.7-1B"
    _CLOUD.update(api_base=api_base.rstrip("/"), api_model=model, api_key=key)
    print(f"[mm] cloud VLM: model={model} base={api_base}", file=sys.stderr)


def caption_frame_cloud(jpg: Path, prompt: str, ocr: bool,
                        timeout: int = 180, retries: int = 2) -> str:
    base, model, key = _CLOUD["api_base"], _CLOUD["api_model"], _CLOUD["api_key"]
    b64 = base64.b64encode(jpg.read_bytes()).decode("utf-8")
    ext = jpg.suffix.lower()
    mime = "image/png" if ext == ".png" else "image/jpeg"
    num_predict = 1024 if ocr else 160
    payload = {
        "model": model,
        "stream": False,
        "temperature": 0.2,
        "max_tokens": num_predict,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url",
                     "image_url": {"url": f"data:{mime};base64,{b64}"}}
                ]
            }
        ]
    }
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            f"{base}/chat/completions", data=data,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                resp = json.loads(r.read().decode("utf-8"))
            msg = resp.get("choices", [{}])[0].get("message", {})
            text = (msg.get("content") or "").strip()
            if "</think>" in text:
                text = text.rsplit("</think>", 1)[1].strip()
            if not ocr:
                text = text.replace("\n", " ").strip()
            return text
        except (urllib.error.HTTPError, urllib.error.URLError,
                TimeoutError, OSError):
            if attempt == retries:
                raise
            time.sleep(5)
    return ""


def caption_frame(host: str, model: str, jpg: Path, prompt: str, ocr: bool) -> str:
    if _CLOUD["api_base"]:
        return caption_frame_cloud(jpg, prompt, ocr)
    b64 = base64.b64encode(jpg.read_bytes()).decode()
    # think:false disables the reasoning chain on thinking models (MiniCPM, Qwen3, ...)
    # so .response holds only the final answer.
    # num_predict is raised for OCR so full tables/formulas are not truncated; the
    # default caption mode keeps 160 (short captions).
    num_predict = 1024 if ocr else 160
    resp = http_json(
        f"{host}/api/generate",
        {"model": model, "prompt": prompt, "images": [b64],
         "stream": False, "think": False,
         "options": {"temperature": 0.2, "num_predict": num_predict,
                     "num_ctx": 16384}},
    )
    text = resp.get("response", "").strip()
    # Fallback cleanup in case the model still leaks a reasoning chain.
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1].strip()
    # Caption mode collapses newlines (one-line subtitles); OCR mode preserves
    # newlines so Markdown tables survive.
    if not ocr:
        text = text.replace("\n", " ")
    return text


def frames_from(video: Path, out_dir: Path, interval: float, mode: str,
                dedup_fps: float, dedup_hamming: int, max_frames: int,
                hash_size: int = 8, hash_mode: str = "dhash") -> Path:
    """Delegate frame extraction to extract_frames.py (same dir)."""
    here = Path(__file__).resolve().parent
    import subprocess
    cmd = [sys.executable, str(here / "extract_frames.py"),
           "--video", str(video), "--out-dir", str(out_dir / "frames"),
           "--mode", mode]
    if mode == "interval":
        cmd += ["--interval", str(interval)]
    else:  # dedup
        cmd += ["--dedup-fps", str(dedup_fps),
                "--dedup-hamming", str(dedup_hamming),
                "--max-frames", str(max_frames),
                "--hash-size", str(hash_size),
                "--hash-mode", hash_mode]
    subprocess.run(cmd, check=True)
    return out_dir / "frames" / "frames.json"


def _norm_ocr(text: str) -> str:
    """OCR text for similarity: drop ALL whitespace (line breaks and wrap
    points differ between runs) and case."""
    return "".join(text.split()).casefold()


_SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿⁱ"
_SUB = "₀₁₂₃₄₅₆₇₈₉₊₋ₐₑₒₓₔₕₖₗₘₙₚₛₜᵢⱼᵣᵤᵥ"
_CLOCK = r"(?:\d{1,2}:)?\d{1,2}:\d{2}"
_OPS = str.maketrans({"−": "-", "≤": "<=", "≥": ">=", "≠": "!=", "×": "*", "÷": "/"})
_TEX = {"le": "<=", "leq": "<=", "ge": ">=", "geq": ">=", "neq": "!=", "times": "*"}


def _comparison_text(text: str) -> str:
    """Fold common OCR typography for comparison only. Keep original evidence."""
    def group(m):
        value = unicodedata.normalize("NFKC", m[0])
        return value if len(value) == 1 else "{" + value + "}"

    for glyphs, op in ((_SUP, "^"), (_SUB, "_")):
        text = re.sub(f"[{glyphs}]+", lambda m: op + group(m), text)
    text = re.sub("[！-～]", lambda m: chr(ord(m[0]) - 0xFEE0), text).translate(_OPS)
    text = re.sub(r"\\(leq?|geq?|neq|times)\b", lambda m: _TEX[m[1]], text)
    # In TeX x^10 means x^{1}0, not x^{10}. Keep multi-character groups.
    text = re.sub(r"([_^])\{([0-9a-zA-Z])\}", r"\1\2", text)
    text = re.sub(r"\{[^{}\n]*\}", lambda m: re.sub(r"[ \t]+", "", m[0]), text)
    # Ignore detached clock/progress overlays before joining operators. Keep
    # line and word boundaries so a page number cannot become a coefficient.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(rf"(?<!\S)(?<![=<>] ){_CLOCK}(?: ?/ ?{_CLOCK})?(?!\S)", " ", text)
    text = re.sub(r"(?m)^ ?[-*•] ?(?=[a-zA-Z]{2,}(?: |$)|[\u4e00-\u9fff])", "", text)
    return re.sub(r" ?([=<>!±+*/^_-]) ?", r"\1", text)


def _formulas(text: str) -> list[str] | dict[str, str]:
    """Keep case, operand order and grouped scripts even when prose is casefolded."""
    formulas = []
    text = re.sub(r"(?<!\d):|:(?!\d)", " ", text)
    for span in re.findall(r"[a-zA-Zα-ωΑ-Ω0-9.,:=<>!±+*/^_(){}\\-]+", text):
        span = span.strip(".,")
        # Bare hyphens and asterisks also occur in prose and Markdown.
        if re.search(r"[=<>±^_]|\\(?:[dt]?frac|sqrt|bar|overline)\b"
                     r"|^[+-](?:[A-Za-zα-ωΑ-Ω]\b|[A-Za-z]*\()"
                     r"|[+*/-]\d|\d[+*/-]|(?<![A-Za-z])[A-Za-z][+*/-][A-Za-z](?![A-Za-z])", span):
            formulas.append(span)
    # OCR can swap independent columns. Never sort individual operators or
    # values: x=1/y=2 and x=2/y=1 must remain distinguishable.
    if all(re.fullmatch(r"[A-Za-z]=[+-]?\d+(?:\.\d+)?", f) for f in formulas):
        bindings = {f[0]: f[2:] for f in formulas}
        if len(bindings) == len(formulas):
            return bindings
    return formulas


def ocr_texts_differ(prev: str, cur: str, threshold: float = 0.9) -> bool:
    """True when `cur` carries new on-screen knowledge vs `prev`.

    Visual change is not knowledge change: dHash keeps frames for cursor
    blinks, partial redraws and animation noise, and the VLM OCR of two such
    frames is near-identical. Keep small formula edits even if the surrounding
    slide is unchanged. This gate runs after OCR and only drops captions, so
    it cannot save the VLM call for the current frame.
    """
    prev, cur = _comparison_text(prev), _comparison_text(cur)
    a, b = _norm_ocr(prev), _norm_ocr(cur)
    if not a or not b:
        return bool(a) != bool(b)
    if _formulas(prev) != _formulas(cur):
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() < threshold


def to_srt(records: list[dict]) -> str:
    def fmt(sec: float) -> str:
        ms = int(round(sec * 1000))
        h, ms = divmod(ms, 3600_000)
        m, ms = divmod(ms, 60_000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    blocks = []
    for i, r in enumerate(records, 1):
        blocks.append(
            f"{i}\n{fmt(r['start'])} --> {fmt(r['end'])}\n{r['text']}\n"
        )
    return "\n".join(blocks)


def _caption(frame: dict, text: str, out_dir: Path) -> dict:
    """Keep the actual OCR image, including recovered frames, addressable after a move."""
    row = {"start": frame["t"], "end": None, "text": text}
    path, root = Path(frame["file"]).resolve(), out_dir.resolve()
    if path.is_relative_to(root):
        row["frame_file"] = path.relative_to(root).as_posix()
    if "time_source" in frame:
        row["time_source"] = frame["time_source"]
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description="Multimodal captioning via Ollama VLM")
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--model", default="openbmb/minicpm-v4.7:1b")
    ap.add_argument("--mode", choices=["interval", "dedup"], default="interval",
                    help="frame sampling mode (default interval; use dedup for "
                         "slide/PPT/screencast videos)")
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--dedup-fps", type=float, default=1.0,
                    help="dense sample rate in dedup mode (default 1.0)")
    ap.add_argument("--dedup-hamming", type=int, default=10,
                    help="dHash change threshold in dedup mode (default 10)")
    ap.add_argument("--hash-size", type=int, default=8,
                    help="dHash size n -> n*n bits (default 8 = 64 bits)")
    ap.add_argument("--hash-mode", choices=["dhash", "dual"], default="dhash",
                    help="dual = dHash+aHash for flat/gradient content dHash "
                         "cannot see (scale --dedup-hamming ~2x)")
    ap.add_argument("--max-frames", type=int, default=360,
                    help="frame cap in dedup mode (default 360, covers a 3h "
                         "lecture; cluster-stratified when exceeded)")
    ap.add_argument("--prompt-ocr", action="store_true",
                    help="use the table/formula OCR prompt instead of the short "
                         "caption prompt (for slide/PPT videos where ASR misses "
                         "on-screen text/tables/examples)")
    ap.add_argument("--no-ocr-dedup", action="store_true",
                    help="disable the OCR text-change gate (by default "
                         "--prompt-ocr drops near-duplicates unless math "
                         "tokens change)")
    ap.add_argument("--ocr-dedup-threshold", type=float, default=0.9,
                    help="similarity ratio above which two OCR texts count as "
                         "the same slide (default 0.9)")
    ap.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    ap.add_argument("--api-base",
                    default=os.environ.get("V2K_VLM_API_BASE") or os.environ.get("V2K_LLM_API_BASE"),
                    help="OpenAI-compatible chat completions endpoint (e.g. "
                         "https://api.modelbest.cn/v1). When set, bypasses "
                         "Ollama. Cascades from $V2K_VLM_API_BASE / $V2K_LLM_API_BASE.")
    ap.add_argument("--api-model",
                    default=os.environ.get("V2K_VLM_API_MODEL") or os.environ.get("V2K_LLM_API_MODEL"),
                    help="model ID for the cloud endpoint (default MiniCPM-V-4.7-1B).")
    ap.add_argument("--api-key-env",
                    default=os.environ.get("V2K_VLM_API_KEY_ENV") or os.environ.get("V2K_LLM_API_KEY_ENV") or "OPENAI_API_KEY",
                    help="env var name holding the API key (default OPENAI_API_KEY).")
    ap.add_argument("--api-key",
                    default=os.environ.get("V2K_VLM_API_KEY"),
                    help="direct API key (overrides $api_key_env).")
    args = ap.parse_args()

    if not args.video.is_file():
        print(f"[err] video not found: {args.video}", file=sys.stderr)
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.api_base:
        if args.api_model:
            args.model = args.api_model
        elif args.model.startswith("openbmb/"):
            # local ollama tag -> the same model's cloud ID, so the unified
            # default works on the cloud path without extra flags
            args.model = "MiniCPM-V-4.7-1B"
        configure_cloud(args.api_base, args.model, args.api_key_env, args.api_key)
    else:
        ping(args.host, args.model)

    manifest = frames_from(args.video, args.out_dir, args.interval, args.mode,
                           args.dedup_fps, args.dedup_hamming, args.max_frames,
                           hash_size=args.hash_size, hash_mode=args.hash_mode)
    mdata = json.loads(manifest.read_text())
    frames = sorted(mdata["frames"], key=lambda fr: fr["t"])
    prompt = PROMPT_OCR if args.prompt_ocr else PROMPT
    ocr_gate = args.prompt_ocr and not args.no_ocr_dedup
    print(f"[mm] {len(frames)} frames to caption with {args.model}"
          f" ({'OCR' if args.prompt_ocr else 'caption'} prompt"
          f"{', text-dedup gate' if ocr_gate else ''})", file=sys.stderr)

    captions = []
    dropped = 0
    blank = 0
    prev_text: str | None = None
    # Sparse anchors can precede the last successful appeal by minutes.
    # Use the source duration measured during extraction, probing older manifests.
    duration = mdata.get("duration")
    if duration is None:
        from extract_frames import ffprobe_duration
        duration = ffprobe_duration(args.video)
    appeals = mdata.get("suspects") or []
    if not math.isfinite(duration) or duration <= 0 or any(
            not 0 <= fr["t"] < duration for fr in frames + appeals):
        print("[err] frame timestamp outside video duration", file=sys.stderr)
        return 2
    for i, fr in enumerate(frames):
        # At high sampling rates FFmpeg may emit the same source frame twice.
        if captions and fr["t"] == captions[-1]["start"]:
            continue
        t0 = time.time()
        try:
            text = caption_frame(args.host, args.model, Path(fr["file"]), prompt, args.prompt_ocr)
        except Exception as e:
            # a frame the VLM cannot handle (e.g. repetition-limit abort on
            # dense symbol grids) must not kill the whole video
            print(f"[mm] {i+1}/{len(frames)} @ {fr['t']:.1f}s: skipped "
                  f"({type(e).__name__}: {e})", file=sys.stderr)
            continue
        elapsed = time.time() - t0
        if ocr_gate:
            # A blank slide still yields a document: the prompt's table skeleton,
            # a repeated glyph run, or a formula-shaped invention. Drop the frame
            # here (the producer) so no downstream stage has to guess whether an
            # OCR line is real. prev_text is deliberately not updated: a blank
            # frame must not become the baseline the next slide is compared to.
            text = strip_degenerate_visual(text)
            if not text:
                blank += 1
                print(f"[mm] {i+1}/{len(frames)} @ {fr['t']:.1f}s: no readable "
                      f"text — dropped (blank slide)", file=sys.stderr)
                continue
        if ocr_gate and prev_text is not None and \
                not ocr_texts_differ(prev_text, text, args.ocr_dedup_threshold):
            dropped += 1
            print(f"[mm] {i+1}/{len(frames)} @ {fr['t']:.1f}s: OCR text unchanged"
                  f" — dropped (visual change, no knowledge change)", file=sys.stderr)
            continue
        captions.append(_caption(fr, text, args.out_dir))
        prev_text = text
        preview = text.replace("\n", " ")[:60]
        print(f"[mm] {i+1}/{len(frames)} @ {fr['t']:.1f}s ({elapsed:.1f}s): {preview}",
              file=sys.stderr)

    # ---- appeals: OCR-verify dropped-run finals (hash-gate collateral) ----
    # The hash gate is content-blind; a run-final differing from its anchor
    # by dist in (appeal_floor, hamming] was dropped without a content check.
    # OCR it now and admit iff its text is NEW: it must differ from BOTH the
    # previous kept caption (the anchor — anchor itself may have been text-
    # gated, so fall back to the last kept before it) and the NEXT kept
    # caption — a suspect that only mirrors the following slide is a redundant
    # intermediate, not recovered content. Content-level repair with no ASR
    # involvement, so silent videos are covered too. Bounded by extract's
    # --max-suspects cap.
    if appeals and args.prompt_ocr:
        admitted = 0
        for s in appeals:
            if any(c["start"] == s["t"] for c in captions):
                continue
            f = Path(s["file"])
            if not f.is_file():
                continue
            prev_kept = None
            next_kept = None
            for c in captions:
                if c["start"] <= s["anchor_t"] + 0.01:
                    prev_kept = c
                elif c["start"] > s["t"] and next_kept is None:
                    next_kept = c
            try:
                text = caption_frame(args.host, args.model, f, prompt, True)
            except Exception as e:
                # The appeal pass is a *recovery* for frames the hash gate
                # dropped; it must never be able to lose the frames that were
                # already accepted. Observed: one suspect frame made the local
                # server answer HTTP 500, the exception escaped here (this call
                # was the only unwrapped caption_frame in the file) and the
                # whole episode failed after 90 s of good OCR.
                print(f"[mm] appeal @ {s['t']:.1f}s skipped "
                      f"({type(e).__name__}: {e})", file=sys.stderr)
                continue
            if ocr_gate:
                text = strip_degenerate_visual(text)
                if not text:
                    blank += 1
                    continue
            differs_prev = prev_kept is None or ocr_texts_differ(
                prev_kept["text"], text, args.ocr_dedup_threshold)
            differs_next = next_kept is None or ocr_texts_differ(
                next_kept["text"], text, args.ocr_dedup_threshold)
            if differs_prev and differs_next:
                captions.append(_caption(s, text, args.out_dir))
                admitted += 1
                print(f"[mm] appeal ADMITTED @ {s['t']:.1f}s (dist {s.get('dist')}"
                      f" from anchor {s['anchor_t']:.1f}s): "
                      f"{text.replace(chr(10), ' ')[:60]}", file=sys.stderr)
            else:
                why = ("matches anchor" if not differs_prev
                       else "mirrors following slide")
                print(f"[mm] appeal dismissed @ {s['t']:.1f}s — {why}",
                      file=sys.stderr)
        print(f"[mm] appeals: {admitted}/{len(appeals)} admitted "
              f"(hash-gate collateral recovered)", file=sys.stderr)

    # Each kept caption runs until the next KEPT frame (covering dropped
    # duplicates' time). The final caption covers the remaining video.
    captions.sort(key=lambda c: c["start"])
    for i, c in enumerate(captions):
        c["end"] = captions[i + 1]["start"] if i + 1 < len(captions) \
            else duration
    if dropped:
        print(f"[mm] OCR gate dropped {dropped} near-duplicate frame(s)", file=sys.stderr)
    if blank:
        print(f"[mm] dropped {blank} frame(s) with no readable text", file=sys.stderr)

    (args.out_dir / "captions.srt").write_text(to_srt(captions), encoding="utf-8")
    (args.out_dir / "captions.json").write_text(
        json.dumps(captions, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] wrote {args.out_dir/'captions.srt'} and captions.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
