"""An answer visible after the speaker stops must keep its own evidence."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_knowledge as bk  # noqa: E402
import merge_visual as mv  # noqa: E402


def row(start, end, text):
    return {"start": start, "end": end, "text": text}


def test_exact_coverage_beats_lookahead_and_boundary_belongs_to_new_frame():
    slides = [row(0, 9, "第1题"), row(9, 12, "第2题")]
    speech = [row(0, 1, "开始"), row(8, 9, "结束"), row(8.9, 9.1, "下一题")]
    result = mv.merge(speech, slides, semantic=False)
    assert [s["visual_index"] for s in result["segments"]] == [0, 0, 1]
    assert result["reattached"] == 1
    assert [v["matched"] for v in result["visual_blocks"]] == [True, True]


def test_unspoken_tail_is_never_claimed_by_tolerance_or_semantic_swap(tmp_path):
    final = "matrix order transpose"
    speech = [row(0, 1, "intro"), row(8, 9, final)]
    slides = [row(0, 9, "sets events distributions"), row(9, 10, final)]
    result = mv.merge(speech, slides)
    assert result["used_visual"] == 1
    assert result["semantic_swaps"] == 0
    assert [s["visual_index"] for s in result["segments"]] == [0, 0]
    assert "[00:09]" in bk.unmatched_visual_section(result, tmp_path / "merged.json", tmp_path)
    result = mv.merge(speech, slides[1:])
    assert result["used_visual"] == 0
    assert not any(s["visual"] for s in result["segments"])


def test_use_post_swap_identity_even_with_identical_ocr(tmp_path):
    slides = [row(0, 20, "matrix order transpose"), row(20, 40, "sets events distributions"),
              row(40, 50, "matrix order transpose")]
    result = mv.merge([row(22, 25, slides[0]["text"])], slides)
    assert result["segments"][0]["visual_index"] == 0
    assert [v["matched"] for v in result["visual_blocks"]] == [True, False, False]
    section = bk.unmatched_visual_section(result, tmp_path / "merged.json", tmp_path, "en")
    assert "[00:00]" not in section
    assert "[00:20]" in section and "[00:40]" in section
    assert "matrix order transpose" in section and "sets events distributions" in section
    assert "sets events distributions" not in bk.build_interleaved_text(result["segments"])


def test_exact_frame_or_unique_legacy_manifest_entry(tmp_path):
    source, out = tmp_path / "OCR source", tmp_path / "notes"
    frames = source / "frames"
    frames.mkdir(parents=True)
    out.mkdir()
    merged_path = tmp_path / "merged.json"
    regular = frames / "frame_000001.jpg"
    appeal = frames / "suspect_001.jpg"
    regular.touch()
    appeal.touch()
    manifest = {"frames": [{"t": 3, "file": str(regular)}],
                "suspects": [{"t": 3, "file": str(appeal)}, {"t": 7, "file": str(appeal)}]}
    (frames / "frames.json").write_text(json.dumps(manifest))
    merged_path.write_text(json.dumps({
        "visual_source": str(source / "captions.json"),
        "segments": [{"visual": "attached"}],
        "visual_blocks": [
            row(0, 2, "attached"),
            row(2, 3, "no exact match"),
            row(3, 4, "ambiguous"),
            {**row(3, 4, "recorded"), "frame_file": "frames/frame_000001.jpg"},
            row(7, 8, "u = -3"),
        ],
    }))
    data = bk.load_merged(merged_path)
    section = bk.unmatched_visual_section(data, merged_path, out)
    assert "attached" not in section
    assert section.count("[原帧]") == 2
    assert "[00:03] [原帧](../OCR%20source/frames/frame_000001.jpg)" in section
    assert "[00:07] [原帧](../OCR%20source/frames/suspect_001.jpg)" in section
    assert "u = -3" in section
    html = bk.md_to_self_html(section, "demo")
    assert 'href="../OCR%20source/frames/suspect_001.jpg"' in html
    assert str(tmp_path) not in section + html


def test_no_stale_or_external_frame_links(tmp_path):
    for name in ("https://example.invalid/frames/frame_001.jpg", "/frames/frame_001.jpg",
                 "frames/frame_001.jpg", "javascript:alert(1)"):
        assert not bk.frame_link({"frame_file": name}, tmp_path / "merged.json", tmp_path)
    html = bk.md_to_self_html("- [Frame](https://example.invalid/frames/frame_001.jpg)", "demo")
    assert "href=" not in html


def test_cli_preserves_unspoken_frame_even_when_custom_template_omits_timeline(tmp_path, monkeypatch):
    subs, caps = tmp_path / "subtitles.json", tmp_path / "captions.json"
    merged, template = tmp_path / "merged.json", tmp_path / "brief.md"
    out = tmp_path / "notes"
    template.write_text("# {{title}}\n{{summary}}\n")
    subs.write_text(json.dumps({"duration": 10, "segments": [row(0, 8, "First exercise")]}))
    frame = tmp_path / "frames" / "suspect_001.jpg"
    frame.parent.mkdir()
    frame.touch()
    caps.write_text(json.dumps([
        row(0, 8, "Introduction"),
        {**row(8, 10, "Final answer: u = -3"), "frame_file": "frames/suspect_001.jpg"},
    ]))
    monkeypatch.setattr(sys, "argv", ["merge_visual.py", "--subtitles", str(subs),
                                     "--visual", str(caps), "--out", str(merged)])
    assert mv.main() == 0

    def summary(host, model, raw, source, **kwargs):
        assert "Final answer" not in raw
        return {"summary": "Intro", "timeline": "", "key_points": "", "qa": "", "glossary": ""}

    monkeypatch.setattr(bk, "build_analysis", summary)
    monkeypatch.setattr(bk, "build_visual_timeline", lambda *a, **kw: "")
    monkeypatch.setattr(sys, "argv", ["build_knowledge.py", "--subtitles", str(subs),
                                     "--merged", str(merged), "--out-dir", str(out),
                                     "--template", str(template), "--format", "html"])
    assert bk.main() == 0
    markdown = (out / "knowledge.md").read_text(encoding="utf-8")
    html = (out / "knowledge.html").read_text(encoding="utf-8")
    assert "[00:08] [原帧](../frames/suspect_001.jpg)" in markdown
    assert 'href="../frames/suspect_001.jpg"' in html
    assert "Final answer: u = -3" in markdown
    assert "<blockquote>Final answer: u = -3</blockquote>" in html
