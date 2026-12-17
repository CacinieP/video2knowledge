"""The acceptance gate must fail on the defects it claims to catch.

A gate that only ever prints PASS is worse than no gate: it converts "nobody
looked" into "verified". These tests build tiny corpora that contain exactly one
defect each and assert the gate rejects them.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import verify_corpus as vc  # noqa: E402


def _episode(root: Path, name: str, *, knowledge: str = "## 要点速览\n- 一条要点\n",
             notes: str = "## [00:01] 标题\n\n**画面**：板书\n",
             caps=None, cards: str = "question,answer\n母函数是什么？,计数工具\n"):
    d = root / name
    d.mkdir(parents=True)
    (d / "subtitles.json").write_text(json.dumps(
        {"segments": [{"start": 0, "end": 1, "text": "x"}]}), encoding="utf-8")
    (d / "knowledge.md").write_text(knowledge, encoding="utf-8")
    (d / "notes.md").write_text(notes, encoding="utf-8")
    (d / "cards.csv").write_text(cards, encoding="utf-8")
    (d / "notes.html").write_text("<p/>", encoding="utf-8")
    (d / "cards.apkg").write_text("x", encoding="utf-8")
    (d / ".done").write_text("ok", encoding="utf-8")
    if caps is not None:
        (d / "captions.json").write_text(json.dumps(
            [{"start": 0, "end": 1, "text": caps}]), encoding="utf-8")
    return d


def _run(monkeypatch, root: Path, extra: list[str] | None = None) -> int:
    argv = ["verify_corpus.py", str(root)] + (extra or [])
    monkeypatch.setattr(sys, "argv", argv)
    return vc.main()


def test_a_clean_corpus_passes(tmp_path, monkeypatch, capsys):
    _episode(tmp_path, "chap/1_1_ep")
    assert _run(monkeypatch, tmp_path) == 0
    assert "结论: PASS" in capsys.readouterr().out


@pytest.mark.parametrize("field,value", [
    ("notes", "## [00:01] 小标题：母函数定义\n"),      # label echoed as heading
    ("notes", "**画面**：乐谱上有音名与和弦\n"),        # domain word leaked
    ("notes", "**画面**：演示的器材或操作步骤\n"),      # prompt menu transcribed
    ("knowledge", "## 要点速览\n- **可靠性** 合理估计不等于不准确 [01:07]\n"),
    ("knowledge", "## 要点速览\n- 本地模型不可用\n"),   # degraded placeholder
])
def test_each_defect_fails_the_gate(tmp_path, monkeypatch, field, value):
    _episode(tmp_path, "chap/1_1_ep", **{field: value})
    assert _run(monkeypatch, tmp_path) == 1


def test_placeholder_table_row_in_captions_fails(tmp_path, monkeypatch):
    _episode(tmp_path, "chap/1_1_ep", caps="| 无文字 | 无文字 |")
    assert _run(monkeypatch, tmp_path) == 1


def test_a_restated_bullet_fails(tmp_path, monkeypatch):
    _episode(tmp_path, "chap/1_1_ep", knowledge=(
        "## 要点速览\n- **群** 群的定义 [01:00]\n- **群** 群的定义 [02:00]\n"))
    assert _run(monkeypatch, tmp_path) == 1


def test_a_spec_can_retarget_the_gate(tmp_path, monkeypatch):
    """Another course must not inherit this corpus's word list."""
    _episode(tmp_path, "chap/1_1_ep", notes="**画面**：乐谱上有音名\n")
    # default spec flags 乐谱 …
    assert _run(monkeypatch, tmp_path) == 1
    # … a spec without it does not
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"domain_leak": ["旋钮"]}), encoding="utf-8")
    assert _run(monkeypatch, tmp_path, ["--spec", str(spec)]) == 0


def test_an_unknown_spec_key_is_refused(tmp_path, monkeypatch):
    _episode(tmp_path, "chap/1_1_ep")
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"domian_leak": ["x"]}), encoding="utf-8")
    with pytest.raises(SystemExit):
        _run(monkeypatch, tmp_path, ["--spec", str(spec)])


def test_a_tool_warning_in_the_document_or_a_card_fails(tmp_path, monkeypatch):
    """merge_visual's note leaked into a shipped card:

    "求解时需要注意什么？ → 需确保讲述与画面词面重叠极低，画面归属可能错位。"
    """
    _episode(tmp_path, "chap/1_1_ep", knowledge=(
        "## 要点速览\n- 一条要点\n\n需确保讲述与画面词面重叠极低。\n"))
    assert _run(monkeypatch, tmp_path) == 1

    _episode(tmp_path / "b", "chap/1_2_ep")
    (tmp_path / "b/chap/1_2_ep/cards.csv").write_text(
        "question,answer\n要注意什么？,画面归属可能错位。\n", encoding="utf-8")
    assert _run(monkeypatch, tmp_path / "b") == 1


def test_an_empty_corpus_is_not_a_pass(tmp_path, monkeypatch, capsys):
    """0 episodes means the checks never ran; green here would be a lie."""
    assert _run(monkeypatch, tmp_path) == 1
    assert "没有找到任何一集" in capsys.readouterr().out


def test_the_report_records_what_failed(tmp_path, monkeypatch):
    _episode(tmp_path, "chap/1_1_ep", caps="| 列 | 列 |")
    report = tmp_path / "r.json"
    assert _run(monkeypatch, tmp_path, [str(report)]) == 1
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["passed"] is False
    assert data["fails"]["skeleton"] == ["chap/1_1_ep"]


def _verify(tmp_path, monkeypatch, expected):
    report = tmp_path / "report.json"
    assert _run(monkeypatch, tmp_path, [str(report)]) == expected
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["passed"] is (expected == 0)
    return data


def test_issue_38_reports_inverted_caption_and_bad_citation_independently(tmp_path, monkeypatch):
    d = _episode(tmp_path, "demo/one", knowledge="## 时间轴\n- [00:35] u = 3\n")
    (d / "subtitles.json").write_text(json.dumps({
        "duration": 20, "segments": [{"start": 0, "end": 20, "text": "3u = -9"}]
    }))
    (d / "captions.json").write_text(json.dumps([
        {"start": 0, "end": 18}, {"start": 18, "end": 2}
    ]))
    data = _verify(tmp_path, monkeypatch, 1)
    assert data["fails"]["subtitle_interval"] == []
    assert data["fails"]["caption_interval"] == ["demo/one"]
    assert data["fails"]["knowledge_timestamp"] == ["demo/one"]
    issues = data["timing"]["demo/one"]["issues"]
    assert [(i["file"], i.get("index"), i.get("line")) for i in issues] == [
        ("captions.json", 2, None), ("knowledge.md", None, 2)]
    assert issues[1]["seconds"] == 35


def test_every_occurrence_counts_but_each_episode_is_listed_once(tmp_path, monkeypatch, capsys):
    # Synthetic distribution of #38. Include repeat mentions on the same line,
    # outside the timeline, and both of the project's long lecture formats.
    for n, count in enumerate([5, 0, 9, 0, 0, 0, 0, 0]):
        d = _episode(tmp_path, f"course/{n}", knowledge=(
            "## 时间轴\n- [0:00] [100:00] [01:40:00] [参考] 123:45\n"
            "## 问答\n" + "[1:40:01] " * count))
        (d / "source.json").write_text('{"format":{"duration":"6000.25"}}')
    data = _verify(tmp_path, monkeypatch, 1)
    assert data["fails"]["knowledge_timestamp"] == ["course/0", "course/2"]
    assert data["stats"]["knowledge_timestamps"] == 38
    assert data["stats"]["invalid_knowledge_timestamps"] == 14
    assert "14 处" in capsys.readouterr().out
    hits = data["timing"]["course/2"]["issues"]
    assert len(hits) == 9
    assert all(i["line"] == 4 and i["seconds"] == 6001 for i in hits)
    assert len({i["column"] for i in hits}) == 9


def test_source_duration_takes_priority_and_end_is_exclusive_for_points(tmp_path, monkeypatch):
    d = _episode(tmp_path, "ch/ep", knowledge="[00:00] [00:19] [00:20]")
    (d / "source.json").write_text('{"format":{"duration":"20.0"}}')
    (d / "subtitles.json").write_text('{"duration":30,"segments":[{"start":0,"end":20}]}')
    (d / "captions.json").write_text('{"captions":[{"start":0,"end":20}]}')
    data = _verify(tmp_path, monkeypatch, 1)
    assert [i["seconds"] for i in data["timing"]["ch/ep"]["issues"]] == [20]
    (d / "knowledge.md").write_text("[00:00] [00:19]")
    assert not _verify(tmp_path, monkeypatch, 0)["timing"]["ch/ep"]["issues"]


@pytest.mark.parametrize("start,end", [
    (-0.01, 1), (3, 3), (4, 3), (1, 5.001), (None, 1), (False, 1),
    (0, float("nan")), (0, float("inf")), ("x", 1)
])
def test_invalid_asr_and_visual_intervals(tmp_path, monkeypatch, start, end):
    d = _episode(tmp_path, "ch/ep")
    rows = [{"start": start, "end": end}]
    (d / "subtitles.json").write_text(json.dumps({"segments": rows, "duration": 5}))
    (d / "captions.json").write_text(json.dumps({"segments": rows}))
    data = _verify(tmp_path, monkeypatch, 1)
    assert data["fails"]["subtitle_interval"] == data["fails"]["caption_interval"] == ["ch/ep"]
    assert data["stats"]["segs"] == 1
    json.dumps(data, allow_nan=False)


@pytest.mark.parametrize("duration", [None, 0, -1, True, "N/A", "Infinity", "NaN"])
def test_no_usable_duration_is_explicit_and_last_segment_is_not_a_bound(
        tmp_path, monkeypatch, capsys, duration):
    d = _episode(tmp_path, "ch/ep", knowledge="[01:23]")
    sub = {"segments": [{"start": 0, "end": 1}]}
    if duration is not None:
        sub["duration"] = duration
    (d / "subtitles.json").write_text(json.dumps(sub))
    data = _verify(tmp_path, monkeypatch, 0)
    assert data["unverified_duration"] == ["ch/ep"]
    assert "未核验" in capsys.readouterr().out
    assert not data["fails"]["knowledge_timestamp"]
    (d / "captions.json").write_text('[{"start":18,"end":2}]')
    assert _verify(tmp_path, monkeypatch, 1)["fails"]["caption_interval"] == ["ch/ep"]


def test_funasr_speech_end_is_not_media_duration(tmp_path, monkeypatch):
    d = _episode(tmp_path, "ch/ep", knowledge="[00:07]")
    (d / "subtitles.json").write_text('{"duration":5,"segments":[{"start":0,"end":5}]}')
    (d / "asr_engine.txt").write_text("funasr: paraformer-zh + fsmn-vad + ct-punc")
    assert _verify(tmp_path, monkeypatch, 0)["unverified_duration"] == ["ch/ep"]
    (d / "source.json").write_text('{"format":{"duration":"7.4"}}')
    assert not _verify(tmp_path, monkeypatch, 0)["unverified_duration"]


def test_local_video_probe_overrides_asr_and_handles_unavailable_ffprobe(tmp_path, monkeypatch):
    d = _episode(tmp_path, "ch/ep", knowledge="[00:07]")
    video = tmp_path / "my clip.mp4"
    video.touch()
    (d / "frames").mkdir()
    (d / "frames/frames.json").write_text(json.dumps({"video": str(video)}))
    (d / "subtitles.json").write_text('{"duration":10,"segments":[{"start":0,"end":4}]}')

    def probe(cmd, **kwargs):
        assert cmd[0] == "ffprobe" and cmd[-1] == str(video)
        return subprocess.CompletedProcess(cmd, 0, stdout="6.99\n")

    monkeypatch.setattr(subprocess, "run", probe)
    data = _verify(tmp_path, monkeypatch, 1)
    assert data["timing"]["ch/ep"]["duration_source"] == "ffprobe"
    assert data["fails"]["knowledge_timestamp"] == ["ch/ep"]

    def missing(*args, **kwargs):
        raise FileNotFoundError()

    monkeypatch.setattr(subprocess, "run", missing)
    data = _verify(tmp_path, monkeypatch, 0)
    assert data["timing"]["ch/ep"]["duration_source"] == "subtitles.json"
    (d / "asr_engine.txt").write_bytes(b"\xff")
    assert _verify(tmp_path, monkeypatch, 0)["unverified_duration"] == ["ch/ep"]


def test_frame_manifest_duration_survives_a_moved_video(tmp_path, monkeypatch):
    d = _episode(tmp_path, "ch/ep", knowledge="[00:07] [00:08]")
    (d / "asr_engine.txt").write_text("funasr: paraformer-zh")
    (d / "frames").mkdir()
    (d / "frames/frames.json").write_text('{"duration":7.5,"frames":[]}')
    report = _verify(tmp_path, monkeypatch, 1)
    info = report["timing"]["ch/ep"]
    assert info["duration_source"] == "frames/frames.json"
    assert [issue["seconds"] for issue in info["issues"]] == [8]


def test_invalid_clock_fields_fail_even_without_a_duration(tmp_path, monkeypatch):
    _episode(tmp_path, "ch/ep", knowledge="[-00:01] [00:60] [01:60:00] [60:00]")
    data = _verify(tmp_path, monkeypatch, 1)
    assert [i["timestamp"] for i in data["timing"]["ch/ep"]["issues"]] == [
        "[-00:01]", "[00:60]", "[01:60:00]"]


def test_broken_input_cannot_hide_other_timing_errors(tmp_path, monkeypatch):
    d = _episode(tmp_path, "ch/ep", knowledge="[00:30]")
    (d / "source.json").write_text('{"format":{"duration":"10"}}')
    (d / "subtitles.json").write_text("{")
    (d / "captions.json").write_text('[null, {"text":"| 列 | 列 |"}]')
    data = _verify(tmp_path, monkeypatch, 1)
    for key in ("skeleton", "subtitle_interval", "caption_interval", "knowledge_timestamp"):
        assert data["fails"][key] == ["ch/ep"]
