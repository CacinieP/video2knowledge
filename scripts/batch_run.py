#!/usr/bin/env python3
"""batch_run.py — batch-process a whole video library through the full pipeline.

Designed for course libraries (e.g. a CPA term of lectures): walks a root dir
of videos, and per video runs the validated Path-3 chain —

    A: asr_caption.py (small + zh + hotwords, wav deleted after)
    B: mm_caption.py --mode dedup --prompt-ocr --hash-size 16 --dedup-hamming 20
       -> hotwords_from_ocr.py (OCR terms -> course vocab; coverage check;
          --asr-verify re-transcribes when coverage is poor)
       -> merge_visual.py -> build_knowledge.py --merged --format all
       -> build_notes.py --docx --pdf --describe-frames -> gen_apkg.py

Two threads pipeline the two resource pools (faster-whisper CPU vs Ollama),
so stage B of video i overlaps stage A of video i+1. Stage B feeds the OCR
terms of finished videos into course_hotwords.txt, which stage A merges into
the hotwords of LATER videos — the cross-path loop pays off across the batch
without re-running anything. Everything is resumable:
per-video run dirs carry .asr_done / .done / .failed markers — rerun the same
command and finished videos are skipped. A summary CSV + batch.log record
progress; per-video stdout/stderr land in each run dir.

Usage:
    python3 scripts/batch_run.py --root "D:/courses" --out-root runs/batch \
        --order "03,04" --hotwords "@terms.txt" --asr-model small
    python3 scripts/batch_run.py --root ... --dry-run     # show the plan
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hardware_profile import default_text_model  # noqa: E402

DEFAULT_HOTWORDS = (
    "会计要素, 资产负债表, 利润表, 现金流量表, 长期股权投资, 权益法, 成本法, "
    "商誉减值, 资产减值, 金融工具, 持有待售, 终止经营, 收入确认, 履约义务, "
    "可变对价, 租赁负债, 使用权资产, 递延所得税, 暂时性差异, 股份支付, "
    "可转换债券, 借款费用, 或有事项, 预计负债, 政府补助, 售后回租, "
    "ESG, 可持续信息披露, 双重重要性"
)

_print_lock = threading.Lock()
_csv_lock = threading.Lock()

# summary.csv columns. The file is a per-video status table, not a log: one row
# per video, rewritten in place (see Batch.record).
SUMMARY_COLS = ["video", "dur_min", "status", "asr_s", "vlm_s",
                "build_s", "notes_s", "run_dir"]


def log(tag: str, msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] [{tag}] {msg}"
    with _print_lock:
        print(line, flush=True)


def venv_python() -> str:
    for cand in (HERE.parent / ".venv" / "Scripts" / "python.exe",
                 HERE.parent / ".venv" / "bin" / "python"):
        if cand.is_file():
            return str(cand)
    return sys.executable


def sanitize(rel: str) -> str:
    """Run-dir path mirroring the library layout: <course>/<chapter>/<video-stem>.

    Nested (not flattened) so large batches stay browsable and same-named
    files in different chapters cannot collide. Each part is filesystem-safe
    while keeping CJK readable.
    """
    p = Path(rel.replace("\\", "/"))
    parts = [re.sub(r"[\/:*?\"<>|\s.]+", "_", part).strip("_") or "_"
             for part in p.with_suffix("").parts]
    # Keep the extension and original punctuation in the identity, even though
    # they are removed from the readable portion. Windows paths are case-folded
    # by the filesystem, so the suffix also separates case-only names on POSIX.
    digest = hashlib.sha256(p.as_posix().encode("utf-8")).hexdigest()[:16]
    readable = str(Path(*parts))[:180].rstrip("/\\")
    return f"{readable}--{digest}"


def fingerprints(video: Path, args) -> dict[str, str]:
    """Bind resume markers to the source, effective options and pipeline code.

    Size + mtime_ns avoid reading multi-GB videos just to resume. Hotword and
    glossary file contents are included so editing an @file invalidates ASR.
    Accumulated OCR vocabulary is deliberately excluded: it evolves during a
    batch and must not invalidate already-finished videos on every restart.
    """
    stat = video.stat()
    source = [str(video.resolve()), stat.st_size, stat.st_mtime_ns]
    code = hashlib.sha256()
    for path in sorted(HERE.glob("*.py")) + sorted(
            (HERE.parent / "assets").rglob("*.md")):
        code.update(str(path.relative_to(HERE.parent)).encode("utf-8"))
        code.update(path.read_bytes())
    options = {key: value for key, value in vars(args).items()
               if key not in {"root", "out_root", "order", "only", "limit", "dry_run"}}
    options["hotwords"] = load_hotwords(args.hotwords)
    if args.homophone_glossary:
        options["homophone_glossary"] = load_hotwords(args.homophone_glossary)

    def digest(value) -> str:
        return hashlib.sha256(json.dumps(value, sort_keys=True,
                                         default=str).encode("utf-8")).hexdigest()

    asr_keys = {"asr_model", "asr_backend", "asr_python", "hotwords",
                "no_homophone_fix", "homophone_glossary", "homophone_block",
                "no_ocr_hotwords"}
    # Environment overrides affect backend routing, model selection and guards.
    # Hash values rather than persisting credentials into the run manifest.
    env = {k: v for k, v in os.environ.items()
           if k.startswith("V2K_") or k in {"OLLAMA_HOST", "OLLAMA_MODELS"}}
    common = [source, code.hexdigest(), env]
    return {"asr": digest([common, {k: v for k, v in options.items() if k in asr_keys}]),
            "full": digest([common, options])}


def read_manifest(run_dir: Path) -> dict:
    try:
        data = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def completed(run_dir: Path, expected: dict) -> bool:
    return ((run_dir / ".done").is_file()
            and read_manifest(run_dir) == expected
            and (run_dir / "subtitles.json").is_file()
            and (run_dir / "knowledge.md").is_file()
            and (run_dir / "cards.apkg").is_file())


def prepare_run(run_dir: Path, expected: dict) -> None:
    """Invalidate stale checkpoints and allow failed stages to run again."""
    old = read_manifest(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if old.get("asr") != expected["asr"] or not (run_dir / "subtitles.json").is_file():
        (run_dir / ".asr_done").unlink(missing_ok=True)
    # The inner LLM cache keys only model+prompt, not endpoint/environment or
    # pipeline code. A stale outer checkpoint must not replay that old output.
    # Keep the cache on an unchanged failed run so genuine retries still resume.
    if old.get("full") != expected["full"]:
        (run_dir / "build_cache.json").unlink(missing_ok=True)
    (run_dir / ".done").unlink(missing_ok=True)
    (run_dir / ".failed").unlink(missing_ok=True)
    manifest = run_dir / "run_manifest.json"
    tmp = manifest.with_suffix(".tmp")
    tmp.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    tmp.replace(manifest)


def load_hotwords(spec: str) -> str:
    if spec.startswith("@"):
        return ",".join(ln.strip() for ln in
                        Path(spec[1:]).read_text(encoding="utf-8").splitlines()
                        if ln.strip())
    return spec


def asr_backend_args(backend: str, asr_model: str) -> list[str]:
    """CLI args that select the ASR engine for asr_caption.py.

    whisper → faster-whisper with the requested size; funasr → its own script
    (no whisper flags); qwen → the Bailian / Qwen ASR flash backend, whose
    API key comes from the environment (asr_caption.py reads it by name).
    """
    if backend == "qwen":
        return ["--backend", "qwen-asr", "--api-key-env", "DASHSCOPE_API_KEY"]
    if backend == "funasr":
        return []
    return ["--model", asr_model]


def _migrate_row(row: list) -> list:
    """Place an older summary row into the current columns.

    Rows written before `asr_s` was populated had 7 fields for an 8-column
    header, so everything after `status` sat one column to the left (the path
    landed under `notes_s`). Padding at the end keeps that shift and leaves
    `run_dir` empty — the very symptom being fixed — so the missing value is
    inserted at its real position: the ASR timing we never recorded was column 4.
    """
    if len(row) == len(SUMMARY_COLS) - 1:
        return row[:3] + [""] + row[3:]
    row = (row + [""] * len(SUMMARY_COLS))[:len(SUMMARY_COLS)]
    # Already 8 fields, but written by the pad-at-the-end version: the path sits
    # under notes_s and run_dir is empty. Detected by shape, not by version.
    if not row[7] and "/" in row[6]:
        return [row[0], row[1], row[2], ""] + row[3:7]
    return row


class Batch:
    def __init__(self, args):
        self.args = args
        self.py = venv_python()
        # The ASR step may need a different interpreter than the rest: funasr
        # pins an old tokenizers and pulls its own torch, so it lives in its own
        # venv while every other step stays on the main one.
        self.asr_py = (args.asr_python or self.py)
        if args.asr_backend == "qwen":
            import bailian_key
            ok, detail = bailian_key.ensure_env("DASHSCOPE_API_KEY")
            if not ok:
                raise SystemExit(
                    f"--asr-backend qwen needs a Bailian credential ({detail}); "
                    f"run `bl auth login` or export DASHSCOPE_API_KEY")
            log("A", f"ASR backend qwen-asr (Bailian Qwen ASR flash, "
                     f"credential profile: {detail})")
        if args.asr_backend == "funasr":
            if not args.asr_python:
                log("A", "WARN: --asr-backend funasr without --asr-python; using the "
                         "main venv, which usually cannot import funasr")
            elif not Path(self.asr_py).is_file():
                raise SystemExit(f"--asr-python not found: {self.asr_py}")
        self.out_root: Path = args.out_root
        self.out_root.mkdir(parents=True, exist_ok=True)
        self.summary = self.out_root / "summary.csv"
        # Existing rows are loaded so a resumed batch keeps one row per video
        # instead of appending a second, contradictory one.
        self._rows: dict[str, list] = {}
        self._load_rows()
        if not self.summary.exists():
            self._write_summary()
        self.logf = open(self.out_root / "batch.log", "a", encoding="utf-8")
        self.log_lock = threading.Lock()
        self.course_vocab = self.out_root / "course_hotwords.txt"
        self.done_count = 0
        self.failed_count = 0
        self._asr_secs: dict[str, float] = {}   # run_dir -> ASR wall time
        self.total = 0
        self.t0 = time.time()

    def _load_rows(self) -> None:
        """Read an existing summary.csv into `_rows` (video -> row)."""
        self._rows = {}
        if not self.summary.exists():
            return
        try:
            with self.summary.open(encoding="utf-8", newline="") as f:
                for r in csv.reader(f):
                    if r and r[0] and r[0] != SUMMARY_COLS[0]:
                        self._rows[r[0]] = _migrate_row(r)
        except (OSError, csv.Error):
            self._rows = {}

    def _write_summary(self) -> None:
        """Rewrite summary.csv atomically, preserving row order of first sighting."""
        tmp = self.summary.with_name(self.summary.name + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(SUMMARY_COLS)
            for r in self._rows.values():
                w.writerow(r)
        tmp.replace(self.summary)

    def record(self, row: list) -> None:
        """Upsert one video's status row.

        This used to append blindly, so every retry left another line for the
        same episode with a contradictory status. Measured on the 组合数学
        library: 1.1.1 appeared four times as failed/failed/done/done, and the
        surviving `run_dir` cells pointed at an install path that had since
        moved. A batch driver's summary is read to answer "how far did it get",
        which an append-only log cannot answer. N is one row per video, so
        rewriting the file is cheaper than reasoning about partial updates.
        """
        with _csv_lock:
            if len(row) != len(SUMMARY_COLS):
                # silent column drift is how the header grew asr_s it never got
                raise ValueError(
                    f"summary row has {len(row)} fields, expected "
                    f"{len(SUMMARY_COLS)}: {row}")
            self._rows[str(row[0])] = list(row)
            self._write_summary()

    def blog(self, tag: str, msg: str) -> None:
        with self.log_lock:
            self.logf.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [{tag}] {msg}\n")
            self.logf.flush()

    def run(self, cmd: list[str], log_path: Path, tag: str) -> float:
        t = time.time()
        with log_path.open("a", encoding="utf-8") as lf:
            r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            raise RuntimeError(f"exit {r.returncode}: {' '.join(cmd[:6])}...")
        return time.time() - t

    def try_run(self, cmd: list[str], log_path: Path) -> int:
        """Run without raising — for advisory steps whose exit code we act on."""
        with log_path.open("a", encoding="utf-8") as lf:
            r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
        return r.returncode

    def _effective_hotwords(self, run_dir: Path) -> str:
        """Manual hotwords + accumulated course OCR vocabulary (if any), as an
        @file for asr_caption.py. Manual terms stay first; the total is capped
        so whisper's initial_prompt stays inside its token budget."""
        if self.args.no_ocr_hotwords:
            return self.args.hotwords
        terms: list[str] = []
        for t in load_hotwords(self.args.hotwords).replace("、", ";").replace(",", ";").split(";"):
            t = t.strip()
            if t and t not in terms:
                terms.append(t)
        if self.course_vocab.is_file():
            for ln in self.course_vocab.read_text(encoding="utf-8").splitlines():
                ln = ln.strip()
                if ln and ln not in terms:
                    terms.append(ln)
        if not terms:
            return self.args.hotwords
        f = run_dir / "hotwords_effective.txt"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("\n".join(terms[:50]) + "\n", encoding="utf-8")
        return "@" + str(f)

    # --- stage A: audio -> subtitles ------------------------------------------
    def stage_a(self, video: Path, run_dir: Path) -> None:
        if (run_dir / ".asr_done").exists() or (run_dir / ".done").exists():
            return
        run_dir.mkdir(parents=True, exist_ok=True)
        lg = run_dir / "stageA.log"
        log("A", f"ASR start: {video.name}")
        s = self.run(
            [self.asr_py, str(HERE / self._asr_script()),
             "--video", str(video), "--out-dir", str(run_dir),
             *asr_backend_args(self.args.asr_backend, self.args.asr_model),
             "--language", "zh",
             "--hotwords", self._effective_hotwords(run_dir)], lg, "A")
        # kept for the summary row: the column existed in the header from day
        # one but was never written, so every data row was one field short and
        # the whole table shifted left (notes_s held a path, run_dir was empty)
        self._asr_secs[str(run_dir)] = s
        subs = run_dir / "subtitles.json"
        n = len(__import__("json").loads(subs.read_text(encoding="utf-8"))
                .get("segments", [])) if subs.exists() else 0
        if n == 0:
            (run_dir / ".failed").write_text("asr: 0 segments\n", encoding="utf-8")
            raise RuntimeError("ASR produced 0 segments (no speech track?)")
        if not self.args.no_homophone_fix:
            self.fix_homophones(video, run_dir, lg)
        wav = run_dir / "audio_16k.wav"
        if wav.exists():  # ~31 KB/s — do not keep 193 h of it
            wav.unlink()
        (run_dir / ".asr_done").write_text(f"segments={n}\n", encoding="utf-8")
        log("A", f"ASR done: {video.name} ({n} segs, {s:.0f}s)")

    def _asr_script(self) -> str:
        """funasr is a different engine, not just a different model size."""
        return "asr_funasr.py" if self.args.asr_backend == "funasr" else "asr_caption.py"

    def fix_homophones(self, video: Path, run_dir: Path, lg: Path) -> None:
        """Repair domain homophones before anything downstream reads the text.

        Runs here, immediately after ASR and before merge/build/notes, because
        every artifact downstream quotes this text verbatim — a misheard 爬音
        otherwise propagates into doc headings, Anki cards and note quotes.
        Also resyncs subtitles.srt/.vtt, which would otherwise keep the
        uncorrected spelling.
        """
        cmd = [self.py, str(HERE / "fix_homophones.py"),
               "--subtitles", str(run_dir / "subtitles.json")]
        if self.args.homophone_glossary:
            cmd += ["--glossary", self.args.homophone_glossary]
        for w in self.args.homophone_block:
            cmd += ["--block", w]
        rc = self.try_run(cmd, lg)
        if rc == 0:
            rep = run_dir / "homophone_fixes.json"
            if rep.is_file():
                try:
                    n = len(__import__("json").loads(rep.read_text(encoding="utf-8"))
                            .get("changes", []))
                    if n:
                        log("A", f"homophone fix: {n} correction(s) — {video}")
                except Exception:
                    pass
        elif rc == 1:
            # corrections were found but at least one could not be applied;
            # the transcript is still valid, so keep going but say so loudly
            log("A", f"WARN: homophone fix hit offset drift for {run_dir.name} "
                     f"— see homophone_fixes.json")
        else:
            # a corrector that cannot run is not a reason to lose the video,
            # but the text stays uncorrected and the user must know that
            log("A", f"WARN: fix_homophones exited {rc} for {run_dir.name} "
                     f"— transcript left uncorrected")

    # --- stage B: vision -> fusion -> artifacts --------------------------------
    def stage_b(self, video: Path, run_dir: Path) -> None:
        lg = run_dir / "stageB.log"
        name = video.stem
        title = re.sub(r"^\d+[\s.-]*", "", name) or name
        klass = re.sub(r"[^\w\u4e00-\u9fff（）()]+", "",
                       video.parent.name)[:24]
        s = [0.0, 0.0, 0.0]  # vlm, build, notes
        log("B", f"vision+build start: {name}")
        s[0] = self.run(
            [self.py, str(HERE / "mm_caption.py"),
             "--video", str(video), "--out-dir", str(run_dir),
             "--mode", "dedup", "--prompt-ocr",
             "--model", self.args.vlm_model,
             "--hash-size", "16", "--dedup-hamming", "20"], lg, "B")
        # cross-path loop: OCR terms -> course vocab (feeds later stage-A runs)
        # + coverage check against this video's ASR text
        if not self.args.no_ocr_hotwords:
            cmd = [self.py, str(HERE / "hotwords_from_ocr.py"),
                   "--captions", str(run_dir / "captions.json"),
                   "--subtitles", str(run_dir / "subtitles.json"),
                   "--course-vocab", str(self.course_vocab),
                   "--out", str(run_dir / "ocr_hotwords.txt"),
                   "--manual", self.args.hotwords]
            if self.args.asr_verify:
                cmd += ["--fail-under", "0.5"]
            rc = self.try_run(cmd, lg)
            if rc == 3 and self.args.asr_verify:
                log("B", f"ASR verify: coverage too low, re-transcribing {name} "
                         f"with OCR hotwords")
                self.run(
                    [self.asr_py, str(HERE / self._asr_script()),
                     "--video", str(video), "--out-dir", str(run_dir),
                     *self._asr_model_args(), "--language", "zh",
                     "--hotwords", "@" + str(run_dir / "ocr_hotwords.txt")],
                    lg, "B")
            elif rc not in (0, 3):
                log("B", f"hotwords_from_ocr exited {rc} for {name} "
                         f"(continuing — advisory step)")
        s[1] = self.run(
            [self.py, str(HERE / "merge_visual.py"),
             "--subtitles", str(run_dir / "subtitles.json"),
             "--visual", str(run_dir / "captions.json"),
             "--out", str(run_dir / "merged.json")], lg, "B")
        s[2] = self.run(
            [self.py, str(HERE / "build_knowledge.py"),
             "--subtitles", str(run_dir / "subtitles.json"),
             "--merged", str(run_dir / "merged.json"),
             "--out-dir", str(run_dir), "--format", "all", "--title", title,
             "--model", self.args.text_model], lg, "B")
        if not self.args.no_notes:
            s[2] += self.run(
                [self.py, str(HERE / "build_notes.py"),
                 "--subtitles", str(run_dir / "subtitles.json"),
                 "--frames", str(run_dir / "frames" / "frames.json"),
                 "--out-dir", str(run_dir), "--max-frames", "0",  # 0 = auto (1 node/4min, 8-36)
                 "--describe-frames", "--docx", "--pdf", "--title", title,
                 "--model", self.args.text_model,
                 "--vlm-model", self.args.vlm_model], lg, "B")
        self.run(
            [self.py, str(HERE / "gen_apkg.py"),
             "--csv", str(run_dir / "cards.csv"),
             "--out", str(run_dir / "cards.apkg"),
             "--source-id", video.relative_to(self.args.root).as_posix(),
             "--deck", f"{self.args.deck}::{klass}::{title}"], lg, "B")
        (run_dir / ".done").write_text(
            f"vlm={s[0]:.0f}s merge+build={s[1]:.0f}s notes={s[2]:.0f}s\n",
            encoding="utf-8")
        self.finish(video, run_dir, "done", s + [0])

    def finish(self, video: Path, run_dir: Path, status: str, s: list) -> None:
        self.done_count += 1
        if status == "failed":
            self.failed_count += 1
        dur = ""
        try:  # informational duration for the summary row
            dur = f"{__import__('json').loads((run_dir / 'subtitles.json').read_text(encoding='utf-8')).get('duration', 0) / 60:.0f}"
        except Exception:
            pass
        elapsed = time.time() - self.t0
        rate = elapsed / max(self.done_count, 1)
        eta_h = rate * (self.total - self.done_count) / 3600
        log("B", f"({self.done_count}/{self.total}) {status}: {video.name} "
                 f"vlm={s[0]:.0f}s build={s[1]:.0f}s notes={s[2]:.0f}s "
                 f"| ETA {eta_h:.1f}h")
        self.record([str(video), dur, status,
                     f"{self._asr_secs.get(str(run_dir), 0.0):.0f}",
                     *[f"{x:.0f}" for x in s[:3]], str(run_dir)])


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Batch course-library processor")
    ap.add_argument("--root", required=True, type=Path, help="video library root")
    ap.add_argument("--out-root", type=Path, default=Path("runs/batch"))
    ap.add_argument("--asr-model", default="small",
                    help="faster-whisper size (ignored when --asr-backend is "
                         "funasr or qwen)")
    ap.add_argument("--asr-backend", default="whisper",
                    choices=["whisper", "funasr", "qwen"],
                    help="whisper = faster-whisper (GPU, default); funasr = "
                         "Paraformer-large (CPU, better on Mandarin homophones — "
                         "see asr_funasr.py; needs its own venv, see --asr-python); "
                         "qwen = Bailian Qwen ASR flash (qwen-audio-3.0-asr-flash, "
                         "cloud — uploads the extracted audio, resolves the "
                         "credential from ~/.bailian/config.json)")
    ap.add_argument("--asr-python", default="",
                    help="interpreter for the ASR step only — required with "
                         "--asr-backend funasr, whose torch/funasr do not "
                         "co-install with the main venv")
    # V2K_TEXT_MODEL overrides the profile default so one batch run can pin a
    # model without editing the code or the host's detected hardware.
    ap.add_argument("--text-model",
                    default=os.environ.get("V2K_TEXT_MODEL") or default_text_model(),
                    help="Ollama text model for knowledge build + notes "
                         "(default: the profile's model — minicpm-v4.7 on "
                         "every tier, the same pull as the VLM)")
    ap.add_argument("--vlm-model", default="openbmb/minicpm-v4.7:1b")
    ap.add_argument("--hotwords", default=DEFAULT_HOTWORDS)
    ap.add_argument("--deck", default="2026注会会计")
    ap.add_argument("--order", default="",
                    help='comma list of top-level dir substrings, priority order '
                         '(e.g. "03,04,02,01"); remaining dirs appended after')
    ap.add_argument("--only", default="", help="regex — only process matching paths")
    ap.add_argument("--limit", type=int, default=0, help="stop after N NEW videos (0=all)")
    ap.add_argument("--no-notes", action="store_true")
    ap.add_argument("--no-homophone-fix", action="store_true",
                    help="skip the post-ASR homophone corrector "
                         "(scripts/fix_homophones.py); subtitles.srt/.vtt are "
                         "left as ASR wrote them")
    ap.add_argument("--homophone-glossary", default="",
                    help="extra terms for fix_homophones.py, comma separated "
                         "or @file (built-in music terms are always included)")
    ap.add_argument("--homophone-block", action="append", default=[],
                    metavar="WORD",
                    help="never correct this fragment (repeatable), e.g. "
                         "--homophone-block 实度")
    ap.add_argument("--no-ocr-hotwords", action="store_true",
                    help="disable the OCR->hotwords feedback loop (no course "
                         "vocab accumulation, no coverage check)")
    ap.add_argument("--asr-verify", action="store_true",
                    help="when a video's OCR-term coverage in its ASR text "
                         "falls below 50%%, re-transcribe it with the OCR-"
                         "enriched hotwords (costs a second ASR pass per "
                         "affected video)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    videos = [p for p in sorted(args.root.rglob("*"))
              if p.suffix.lower() in (".mp4", ".mkv", ".avi", ".mov", ".flv")
              and not p.name.startswith(".")]
    if args.only:
        rx = re.compile(args.only)
        videos = [p for p in videos if rx.search(str(p))]
    if args.order:
        def rank(p: Path) -> tuple:
            rel = str(p.relative_to(args.root))
            for i, key in enumerate(k.strip() for k in args.order.split(",")):
                if key and key in rel.split("\\")[0].split("/")[0]:
                    return (i, rel)
            return (99, rel)
        videos.sort(key=rank)

    b = Batch(args)
    plan = [(v, args.out_root / sanitize(str(v.relative_to(args.root))),
             fingerprints(v, args)) for v in videos]
    todo = [(v, d, fp) for v, d, fp in plan if not completed(d, fp)]
    b.total = len(todo[:args.limit] if args.limit else todo)
    log("plan", f"{len(plan)} videos, {len(plan) - len(todo)} already done, "
                f"{b.total} to process (limit={args.limit or 'all'})")
    if args.dry_run:
        for v, d, fp in plan[:400]:
            mark = "DONE " if completed(d, fp) else "todo  "
            print(f"  {mark} {v.relative_to(args.root)}")
        b.logf.close()
        return 0

    todo = todo[:args.limit] if args.limit else todo
    for _, d, fp in todo:
        prepare_run(d, fp)

    def worker_a():
        for v, d, _ in todo:
            try:
                b.stage_a(v, d)
            except Exception as e:
                log("A", f"FAILED {v.name}: {e}")
                (d / ".failed").write_text(f"stageA: {e}\n", encoding="utf-8")
                b.blog("A", f"FAILED {v}: {e}\n{traceback.format_exc()}")

    def worker_b():
        for v, d, _ in todo:
            while not (d / ".asr_done").exists() and not (d / ".failed").exists() \
                    and not (d / ".done").exists() and a_thread.is_alive():
                time.sleep(5)
            if (d / ".done").exists():
                continue  # already finished in an earlier invocation — silent
            if (d / ".failed").exists():
                b.finish(v, d, "failed", [0, 0, 0])
                continue
            if not (d / ".asr_done").exists():
                b.blog("B", f"FAILED {v}: ASR worker stopped without a checkpoint")
                b.finish(v, d, "failed", [0, 0, 0])
                continue
            try:
                b.stage_b(v, d)
            except Exception as e:
                log("B", f"FAILED {v.name}: {e}")
                (d / ".failed").write_text(f"stageB: {e}\n", encoding="utf-8")
                b.blog("B", f"FAILED {v}: {e}\n{traceback.format_exc()}")
                b.finish(v, d, "failed", [0, 0, 0])

    a_thread = threading.Thread(target=worker_a, name="stageA", daemon=True)
    a_thread.start()
    worker_b()
    a_thread.join()
    log("end", f"batch complete: {b.done_count} processed this run")
    b.logf.close()
    return 1 if b.failed_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
