#!/usr/bin/env python3
"""Bailian / Qwen sync ASR (Token Plan default: qwen-audio-3.0-asr-flash).

This is the transport + parsing half of the `qwen-asr` backend of
`asr_caption.py`; the chunking/orchestration half lives there so the two cloud
backends share one code path for silence-aligned chunking.

Wire protocol (Bailian DashScope multimodal-generation, sync):

    POST {base}/api/v1/services/aigc/multimodal-generation/generation
    Authorization: Bearer <key>
    {
      "model": "qwen-audio-3.0-asr-flash",
      "input": {"messages": [{"role": "user", "content": [
          {"type": "input_audio",
           "input_audio": {"data": "data:audio/wav;base64,…"}}]}]},
      "parameters": {"format": "wav", "sample_rate": "16000",
                     "language_hints": ["zh"], "context": "<hot words>"}
    }

Response (observed 2026-11, checked against live endpoint):

    {"output": {"output": {"sentence": {"begin_time": 120, "end_time": 8080,
                                        "text": "…",
                                        "words": [{"begin_time": 120,
                                                   "end_time": 400,
                                                   "text": "第",
                                                   "punctuation": ""}, …]}}}}

`begin_time`/`end_time` are MILLISECONDS from the start of the uploaded audio.
One `sentence` object can cover several spoken sentences, so this module splits
on word-level punctuation and gaps to produce subtitle-sized segments.

Keys are never accepted on the command line or stored here: callers pass the
key value in, having read it from an environment variable.
"""
from __future__ import annotations

import base64
import json
import random
import time
import urllib.error
import urllib.request

# Token-plan host, not the pay-as-you-go DashScope root: a wrong key then fails
# closed (401 on the plan host) instead of silently metering the Aliyun account.
DEFAULT_API_BASE = "https://token-plan.cn-beijing.maas.aliyuncs.com"
DEFAULT_MODEL = "qwen-audio-3.0-asr-flash"
SYNC_PATH = "/api/v1/services/aigc/multimodal-generation/generation"

# Sync qwen-audio/ qwen3-asr flash accepts at most ~3 minutes and ~10 MB per
# request. Stay under both: 16 kHz mono PCM is ~32 KB/s, so 3 min ≈ 5.8 MB raw
# / ≈ 7.7 MB base64 — the byte cap bites first on long, lossless chunks.
MAX_SECONDS_PER_REQUEST = 170.0
MAX_WAV_BYTES = 7_000_000

AUDIO_MIME = "audio/wav"
SENTENCE_END = "。！？；!?;"
CLAUSE_END = "，、,：:"


def build_request(model: str, wav_bytes: bytes, language: str | None = None,
                  context: str | None = None, sample_rate: int = 16000) -> dict:
    """Build the sync ASR request body.

    `context` is Bailian's enhancement word list ("must contain the target
    words themselves", max 400 chars) — the closest thing to hot words; it is
    NOT a free-form prompt.
    """
    data_uri = f"data:{AUDIO_MIME};base64," + base64.b64encode(wav_bytes).decode()
    params: dict = {"format": "wav", "sample_rate": str(sample_rate)}
    if language and language != "auto":
        params["language_hints"] = [language]
    if context:
        params["context"] = context[:400]
    return {
        "model": model,
        "input": {"messages": [{"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": data_uri}},
        ]}]},
        "parameters": params,
    }


def _walk_sentences(node) -> list[dict]:
    """Collect every sentence-shaped dict from a response body.

    The endpoint nests the payload as output.output.sentence today, but the
    wrapper level has moved before; walking by shape instead of by fixed path
    keeps this working without silently returning "no speech".
    """
    found: list[dict] = []
    if isinstance(node, dict):
        if isinstance(node.get("words"), list) or "begin_time" in node:
            found.append(node)
            return found
        for value in node.values():
            found.extend(_walk_sentences(value))
    elif isinstance(node, list):
        for value in node:
            found.extend(_walk_sentences(value))
    return found


def _ms(value) -> float:
    try:
        return float(value) / 1000.0
    except (TypeError, ValueError):
        return 0.0


def flatten_words(payload: dict) -> list[dict]:
    """sentence/word dicts → [{start, end, text}] with punctuation re-attached.

    Word text excludes the punctuation character, which arrives in its own
    field; dropping it would silently remove every comma and full stop from
    the transcript and from the SRT.

    The response repeats the same sentence payload at two nesting levels
    (`output.sentence` and `output.output.sentence`), so identical
    (start,end,text) tokens are deduplicated — otherwise every subtitle cue
    appears twice in the .srt.
    """
    words: list[dict] = []
    seen: set[tuple[float, float, str]] = set()

    def add(start: float, end: float, text: str) -> None:
        key = (start, end, text)
        if text and key not in seen:
            seen.add(key)
            words.append({"start": start, "end": end, "text": text})

    for sent in _walk_sentences(payload):
        sent_words = sent.get("words")
        if isinstance(sent_words, list) and sent_words:
            for w in sent_words:
                if not isinstance(w, dict):
                    continue
                text = (w.get("text") or "").strip()
                text += w.get("punctuation") or ""
                add(_ms(w.get("begin_time")), _ms(w.get("end_time")), text)
            continue
        # No word timings (short/odd audio): keep the sentence as one token so
        # the transcript is not thrown away.
        add(_ms(sent.get("begin_time")), _ms(sent.get("end_time")),
            (sent.get("text") or "").strip())
    return [w for w in words if w["start"] <= w["end"]]


def words_to_segments(words: list[dict], offset: float = 0.0,
                      max_seconds: float = 8.0, max_chars: int = 42,
                      gap_split: float = 1.2) -> list[dict]:
    """Group word timings into subtitle-sized segments.

    Splits on sentence-ending punctuation, long pauses, or a length cap, and
    applies `offset` (seconds) to every timestamp — the caller transcribes
    chunks, and each chunk's word times start at zero.
    """
    segs: list[dict] = []
    buf: list[str] = []
    start = end = 0.0

    def flush() -> None:
        nonlocal buf, start, end
        text = "".join(buf).strip()
        if text:
            segs.append({"start": round(start + offset, 3),
                         "end": round(max(end, start) + offset, 3),
                         "text": text})
        buf, start, end = [], 0.0, 0.0

    for w in words:
        if not buf:
            start = w["start"]
        elif w["start"] - end > gap_split:
            flush()
            start = w["start"]
        buf.append(w["text"])
        end = w["end"]
        last = w["text"].strip()[-1:]
        joined = "".join(buf)
        if last and last in SENTENCE_END:
            flush()
        elif (end - start) >= max_seconds or len(joined) >= max_chars:
            flush()
    flush()
    return segs


def parse_response(payload: dict, offset: float = 0.0) -> list[dict]:
    """Response JSON → canonical subtitle segments."""
    return words_to_segments(flatten_words(payload), offset=offset)


def _error_text(exc: urllib.error.HTTPError) -> str:
    body = ""
    try:
        body = exc.read().decode("utf-8", "replace")[:600]
    except Exception:
        pass
    detail = body
    try:
        parsed = json.loads(body)
        message = parsed.get("message") or body
        code = parsed.get("code")
        detail = f"{code}: {message}" if code and str(code) not in str(message) \
            else message
    except Exception:
        pass
    return f"HTTP {exc.code}: {detail}"


def transcribe_chunk(path, api_base: str, api_key: str, model: str,
                     language: str | None = None, context: str | None = None,
                     tries: int = 4, timeout: int = 180) -> dict:
    """POST one wav file to the sync ASR endpoint and return the parsed JSON.

    Retries only transport errors and 5xx/429: a 400/401/403 is a configuration
    mistake (wrong key, wrong model, unsupported format) and repeating it just
    burns time before the same failure.
    """
    base = (api_base or DEFAULT_API_BASE).rstrip("/")
    url = base + SYNC_PATH
    wav_bytes = path.read_bytes()
    if len(wav_bytes) > MAX_WAV_BYTES:
        raise RuntimeError(
            f"chunk {path.name} is {len(wav_bytes)/1e6:.1f} MB, above the "
            f"{MAX_WAV_BYTES/1e6:.1f} MB per-request cap; lower --chunk-seconds")
    body = json.dumps(build_request(model, wav_bytes, language, context)).encode()
    headers = {"Authorization": f"Bearer {api_key}",
               "Content-Type": "application/json"}
    last = ""
    for attempt in range(tries):
        req = urllib.request.Request(url, data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last = _error_text(e)
            if e.code in (429, 500, 502, 503, 504) and attempt < tries - 1:
                time.sleep(min(30, 2 ** attempt) + random.uniform(0, 1))
                continue
            raise RuntimeError(f"qwen-asr request failed — {last}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = f"{type(e).__name__}: {e}"
            if attempt < tries - 1:
                time.sleep(min(30, 2 ** attempt) + random.uniform(0, 1))
                continue
            raise RuntimeError(f"qwen-asr request failed — {last}") from e
    raise RuntimeError(f"qwen-asr request failed — {last}")