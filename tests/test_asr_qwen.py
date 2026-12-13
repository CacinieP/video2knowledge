#!/usr/bin/env python3
"""test_asr_qwen.py — the `qwen-asr` backend: request shape, response parsing,
subtitle segmentation and Bailian credential resolution.

Nothing here touches the network or ffmpeg: HTTP is stubbed, and only the pure
functions plus the resolver are exercised. The end-to-end upload path is covered
by a real run, not by a test that would need a Bailian key.

What is easy to get quietly wrong and pinned here:

1. the sync endpoint nests the sentence payload twice
   (`output.sentence` AND `output.output.sentence`) — a naive walk duplicates
   every subtitle cue;
2. word text excludes the punctuation character, which arrives in its own
   field — dropping it removes every comma and full stop from the transcript;
3. word timings are milliseconds relative to the uploaded chunk, so chunk
   offsets must be applied or every chunk starts again at 00:00;
4. a 401/400 must fail immediately with the server's message, while 429/5xx
   are worth retrying.
"""
from __future__ import annotations

import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))

import asr_qwen  # noqa: E402
import bailian_key  # noqa: E402


# --------------------------------------------------------------------------
# request shape
# --------------------------------------------------------------------------

def test_build_request_uses_an_inline_audio_data_uri():
    body = asr_qwen.build_request("qwen-audio-3.0-asr-flash", b"RIFFxxxx",
                                  language="zh")
    assert body["model"] == "qwen-audio-3.0-asr-flash"
    part = body["input"]["messages"][0]["content"][0]
    assert part["type"] == "input_audio"
    assert part["input_audio"]["data"].startswith("data:audio/wav;base64,")
    assert body["parameters"]["format"] == "wav"
    assert body["parameters"]["sample_rate"] == "16000"
    assert body["parameters"]["language_hints"] == ["zh"]


def test_build_request_omits_language_hints_for_auto():
    body = asr_qwen.build_request("m", b"RIFF", language="auto")
    assert "language_hints" not in body["parameters"]


def test_build_request_truncates_context_to_400_chars():
    body = asr_qwen.build_request("m", b"RIFF", context="词" * 900)
    assert len(body["parameters"]["context"]) == 400


def test_sync_path_is_the_bailian_multimodal_endpoint():
    assert asr_qwen.SYNC_PATH == \
        "/api/v1/services/aigc/multimodal-generation/generation"


# --------------------------------------------------------------------------
# response parsing
# --------------------------------------------------------------------------

def _payload(text="第一句话。", words=None):
    """The real nesting: output.sentence and output.output.sentence are the
    same object, which is what caused duplicated cues before dedupe."""
    sent = {"begin_time": 120, "end_time": 2400, "text": text,
            "words": words if words is not None else [
                {"begin_time": 120, "end_time": 600, "text": "第一句话",
                 "punctuation": "。"}]}
    return {"output": {"sentence": sent, "text": text, "output": {
        "sentence": sent, "text": text}}, "usage": {}}


def test_duplicated_nested_sentence_does_not_duplicate_words():
    words = asr_qwen.flatten_words(_payload())
    assert len(words) == 1
    assert words[0] == {"start": 0.12, "end": 0.6, "text": "第一句话。"}


def test_word_times_are_converted_from_milliseconds():
    words = asr_qwen.flatten_words(_payload(words=[
        {"begin_time": 1500, "end_time": 2750, "text": "中间", "punctuation": ""}]))
    assert words[0]["start"] == pytest.approx(1.5)
    assert words[0]["end"] == pytest.approx(2.75)


def test_punctuation_is_reattached_to_the_word():
    words = asr_qwen.flatten_words(_payload(words=[
        {"begin_time": 0, "end_time": 100, "text": "你好", "punctuation": "，"},
        {"begin_time": 100, "end_time": 200, "text": "世界", "punctuation": "。"}]))
    assert [w["text"] for w in words] == ["你好，", "世界。"]


def test_sentence_without_word_timings_falls_back_to_its_own_text():
    words = asr_qwen.flatten_words(
        {"output": {"sentence": {"begin_time": 0, "end_time": 1200,
                                 "text": "没有逐字时间戳"}}})
    assert words == [{"start": 0.0, "end": 1.2, "text": "没有逐字时间戳"}]


def test_lists_of_sentences_are_flattened():
    words = asr_qwen.flatten_words({"output": {"sentence": [
        {"begin_time": 0, "end_time": 500, "text": "一。"},
        {"begin_time": 600, "end_time": 900, "text": "二。"}]}})
    assert [w["text"] for w in words] == ["一。", "二。"]


def test_empty_payload_yields_no_words():
    assert asr_qwen.flatten_words({"output": {}}) == []


# --------------------------------------------------------------------------
# segmentation
# --------------------------------------------------------------------------

WORDS = [
    {"start": 0.1, "end": 0.5, "text": "你好，"},
    {"start": 0.6, "end": 1.2, "text": "世界。"},
    {"start": 3.0, "end": 3.4, "text": "第二段"},
    {"start": 3.4, "end": 3.9, "text": "。"},
]


def test_segments_split_on_sentence_end_punctuation():
    segs = asr_qwen.words_to_segments(WORDS)
    assert [s["text"] for s in segs] == ["你好，世界。", "第二段。"]


def test_segments_split_on_a_long_pause():
    segs = asr_qwen.words_to_segments([
        {"start": 0.0, "end": 1.0, "text": "继续"},
        {"start": 5.0, "end": 6.0, "text": "说。"}], gap_split=1.2)
    assert [s["text"] for s in segs] == ["继续", "说。"]


def test_segments_split_when_too_long():
    words = [{"start": i * 0.5, "end": i * 0.5 + 0.5, "text": "字"}
             for i in range(20)]
    segs = asr_qwen.words_to_segments(words, max_seconds=2.0)
    assert len(segs) > 1
    assert all(s["end"] - s["start"] <= 2.5 for s in segs)


def test_chunk_offset_is_applied_to_every_timestamp():
    segs = asr_qwen.words_to_segments(WORDS, offset=60.0)
    assert segs[0]["start"] == pytest.approx(60.1)
    assert segs[-1]["end"] == pytest.approx(63.9)


def test_parse_response_applies_the_offset():
    segs = asr_qwen.parse_response(_payload(), offset=120.0)
    assert segs == [{"start": 120.12, "end": 120.6, "text": "第一句话。"}]


# --------------------------------------------------------------------------
# HTTP error handling (stubbed transport)
# --------------------------------------------------------------------------

class _HTTPError(urllib.error.HTTPError):
    def __init__(self, code, body):
        super().__init__("u", code, "err", {}, io.BytesIO(body.encode()))


def _chunk(tmp_path):
    p = tmp_path / "chunk.wav"
    p.write_bytes(b"RIFF" + b"\0" * 64)
    return p


def test_a_401_fails_immediately_with_the_server_message(monkeypatch, tmp_path):
    calls = []

    def fake_urlopen(req, timeout=0):
        calls.append(1)
        raise _HTTPError(401, json.dumps(
            {"code": "InvalidApiKey", "message": "Invalid API-key provided."}))

    monkeypatch.setattr(asr_qwen.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError) as ei:
        asr_qwen.transcribe_chunk(_chunk(tmp_path), api_base="https://x",
                                  api_key="sk-bad", model="m")
    assert "InvalidApiKey" in str(ei.value)
    assert len(calls) == 1  # a config error is not retried


def test_a_500_is_retried_then_succeeds(monkeypatch, tmp_path):
    calls = []

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(_payload()).encode()

    def fake_urlopen(req, timeout=0):
        calls.append(1)
        if len(calls) == 1:
            raise _HTTPError(503, "upstream")
        return Resp()

    monkeypatch.setattr(asr_qwen.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(asr_qwen.time, "sleep", lambda s: None)
    payload = asr_qwen.transcribe_chunk(_chunk(tmp_path), api_base="https://x",
                                        api_key="sk-ok", model="m")
    assert len(calls) == 2
    assert asr_qwen.parse_response(payload)


def test_oversized_chunk_is_rejected_before_upload(monkeypatch, tmp_path):
    big = tmp_path / "big.wav"
    big.write_bytes(b"RIFF" + b"\0" * (asr_qwen.MAX_WAV_BYTES + 1))
    called = []
    monkeypatch.setattr(asr_qwen.urllib.request, "urlopen",
                        lambda *a, **k: called.append(1))
    with pytest.raises(RuntimeError) as ei:
        asr_qwen.transcribe_chunk(big, api_base="https://x", api_key="k",
                                  model="m")
    assert "chunk-seconds" in str(ei.value)
    assert not called


# --------------------------------------------------------------------------
# credential resolution (bailian_key.py)
# --------------------------------------------------------------------------

CONFIG = {
    "token-plan": {"api_key": "sk-sp-plan", "base_url":
                   "https://token-plan.cn-beijing.maas.aliyuncs.com"},
    "api_key": "sk-ws-workspace",
    "base_url": "https://llm-workspace.cn-beijing.maas.aliyuncs.com",
}


def test_token_plan_is_the_default_profile():
    assert bailian_key.DEFAULT_PROFILE == "token-plan"


def test_token_plan_profile_uses_the_plan_host():
    key, base = bailian_key.resolve(CONFIG, "token-plan")
    assert key == "sk-sp-plan"
    assert base.startswith("https://token-plan.")


def test_workspace_profile_is_refused_without_the_payg_flag(monkeypatch):
    """A metered pay-as-you-go charge must never be one wrong default away."""
    monkeypatch.delenv("BAILIAN_ALLOW_PAYG", raising=False)
    with pytest.raises(bailian_key.ResolveError) as ei:
        bailian_key.resolve(CONFIG, "workspace")
    assert "PAY-AS-YOU-GO" in str(ei.value)


def test_workspace_profile_works_with_an_explicit_opt_in(monkeypatch):
    monkeypatch.setenv("BAILIAN_ALLOW_PAYG", "1")
    key, base = bailian_key.resolve(CONFIG, "workspace")
    assert key == "sk-ws-workspace"
    assert base == bailian_key.DASHSCOPE_ROOT


def test_missing_key_names_the_problem_without_echoing_anything():
    with pytest.raises(bailian_key.ResolveError) as ei:
        bailian_key.resolve({"token-plan": {}}, "token-plan")
    assert "api_key" in str(ei.value)


def test_env_export_writes_shell_safe_exports(tmp_path, capsys, monkeypatch):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(CONFIG), encoding="utf-8")
    monkeypatch.delenv("V2K_TEST_ASR_KEY", raising=False)
    rc = bailian_key.main(["--config", str(cfg), "--env-name", "V2K_TEST_ASR_KEY"])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.startswith("export V2K_TEST_ASR_KEY=sk-sp-plan\n")
    assert "export ASR_API_BASE=https://token-plan.cn-beijing.maas.aliyuncs.com\n" in out
    assert "export ASR_BAILIAN_PROFILE=token-plan\n" in out


def test_an_existing_environment_export_wins(tmp_path, capsys, monkeypatch):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(CONFIG), encoding="utf-8")
    monkeypatch.setenv("V2K_TEST_ASR_KEY", "sk-operator")
    rc = bailian_key.main(["--config", str(cfg), "--env-name", "V2K_TEST_ASR_KEY"])
    assert rc == 0
    assert capsys.readouterr().out == ""


def test_a_missing_config_file_is_a_clean_error(tmp_path, capsys):
    rc = bailian_key.main(["--config", str(tmp_path / "nope.json"),
                           "--env-name", "V2K_TEST_ASR_KEY"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "bl auth login" in err

# --------------------------------------------------------------------------
# batch + env plumbing
# --------------------------------------------------------------------------

def test_batch_selects_the_qwen_backend_without_whisper_flags():
    import batch_run

    assert batch_run.asr_backend_args("qwen", "small") == [
        "--backend", "qwen-asr", "--api-key-env", "DASHSCOPE_API_KEY"]
    assert batch_run.asr_backend_args("whisper", "small") == ["--model", "small"]
    assert batch_run.asr_backend_args("funasr", "small") == []


def test_qwen_batch_backend_is_a_cli_choice(monkeypatch, tmp_path):
    import batch_run
    monkeypatch.setattr(sys, "argv", [
        "batch_run", "--root", str(tmp_path), "--out-root", str(tmp_path / "o"),
        "--asr-backend", "qwen", "--dry-run"])
    # parse only — --dry-run keeps it from touching models or the network
    assert batch_run.main() == 0


def test_ensure_env_populates_the_environment(tmp_path, monkeypatch):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(CONFIG), encoding="utf-8")
    monkeypatch.delenv("V2K_TEST_ASR_KEY", raising=False)
    monkeypatch.delenv("ASR_API_BASE", raising=False)
    ok, detail = bailian_key.ensure_env("V2K_TEST_ASR_KEY", config=cfg)
    assert ok and detail == "token-plan"
    import os
    assert os.environ["V2K_TEST_ASR_KEY"] == "sk-sp-plan"


def test_ensure_env_keeps_an_operator_export(tmp_path, monkeypatch):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(CONFIG), encoding="utf-8")
    monkeypatch.setenv("V2K_TEST_ASR_KEY", "sk-operator")
    ok, detail = bailian_key.ensure_env("V2K_TEST_ASR_KEY", config=cfg)
    assert ok and "already set" in detail


def test_ensure_env_reports_a_missing_config(tmp_path, monkeypatch):
    monkeypatch.delenv("V2K_TEST_ASR_KEY", raising=False)
    ok, detail = bailian_key.ensure_env("V2K_TEST_ASR_KEY",
                                        config=tmp_path / "nope.json")
    assert not ok
    assert "bl auth login" in detail
