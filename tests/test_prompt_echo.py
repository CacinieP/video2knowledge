"""Prompt text must never come back as content, and a blank slide must not ship.

Every defect below was measured on the 组合数学 (Tsinghua) library this skill
converted — 96 episodes, 12.1 h — not inferred from reading the code, and each
one had already reached the deliverable (notes.md / knowledge.md / cards.csv).

1. `| 列 | 列 |`. mm_caption's OCR prompt used that literal skeleton as its
   table example. It appeared in 96/96 videos, and 5.7% of all OCR lines were
   pure header/separator rows: the model was transcribing the prompt.
2. The 画面 prompt was written for a piano course ("按优先级：1) 乐谱/板书…
   音名、和弦、拍号") and shipped as the default for every subject. Its own
   menu text was the 画面 line in 68/96 notes, and "乐谱" — a piano noun —
   appeared in all 96 notes of a mathematics course.
3. A worked example in the bullets prompt ("**可靠性** … 合理估计不等于不准确
   [01:07]") was reproduced as real lecture content: verbatim in 49/96
   documents, in some paraphrase in 62/96.
4. "小标题：" survived _strip_line_label, so 790 node headings shipped as
   "## [01:29] 小标题：母函数定义与概念".

The rule these tests protect: prompt text is instruction, never content. An
empty field is an honest gap; a fabricated one propagates into notes, cards and
answers where nobody can tell it apart from what the lecturer said.
"""
from __future__ import annotations

import sys
from pathlib import Path
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import batch_run as batch  # noqa: E402
import build_knowledge as bk  # noqa: E402
import build_notes as bn  # noqa: E402
import mm_caption as mm  # noqa: E402


# --------------------------------------------------------------------------
# 1. the table skeleton is not content
# --------------------------------------------------------------------------

# verbatim from the run: frame 7 of 3.1.1, where the header row is the prompt's
# own example and only the two content rows came from the slide
FRAME_WITH_SKELETON = "| 列 | 列 |\n| --- | --- |\n| 左 | 1 |\n| 右 | 1 |"

# verbatim: a frame whose entire OCR was the skeleton
FRAME_SKELETON_ONLY = "| 列 | 列 |\n| --- | --- |\n"


def test_skeleton_rows_are_dropped_but_real_rows_survive():
    out = bk.strip_degenerate_visual(FRAME_WITH_SKELETON)
    assert "列" not in out
    assert "---" not in out
    assert out == "| 左 | 1 |\n| 右 | 1 |"


def test_a_frame_that_was_only_a_skeleton_becomes_empty():
    assert bk.strip_degenerate_visual(FRAME_SKELETON_ONLY) == ""


def test_decode_loop_collapses_to_one_line():
    # verbatim from the run: the same glyph repeated to the token budget
    loop = "天\n000000\n000000\n000000\n000000"
    assert bk.strip_degenerate_visual(loop) == "天\n000000"


def test_a_repeated_table_row_is_not_a_decode_loop():
    """Two identical rows can be real (two equal cells); three is a loop."""
    table = "| 是 | 是 |\n| 是 | 是 |"
    assert bk.strip_degenerate_visual(table) == table


def test_real_formulas_pass_through_untouched():
    ocr = ("• G(x)=x²+2x³+3x⁴+4x⁵+5x⁶+6x⁷\n"
           "| 列 | 列 |\n"
           "| --- | --- |\n"
           "| 6 | 5 |")
    out = bk.strip_degenerate_visual(ocr)
    assert "G(x)=x²+2x³+3x⁴+4x⁵+5x⁶+6x⁷" in out
    assert "| 6 | 5 |" in out


def test_hallucinated_maths_is_kept_not_silently_repaired():
    """Honest limitation, pinned as a test.

    The title slide of 3.1.1 (a course logo, no formula anywhere) OCR'd as
    "P² = 81 / (262500 / 99)". That is a hallucination and this filter does not
    detect it — shape tests cannot. Pretending otherwise would make the next
    reader trust the OCR layer further than the evidence supports. What the
    filter guarantees is narrower: it removes layout noise. The remedy for
    invented glyphs is the prompt plus the frame image kept in the note.
    """
    invented = "P² = 81 / (262500 / 99)\n(8 - 3) = 3.36"
    assert bk.strip_degenerate_visual(invented) == invented


def test_fusion_input_is_filtered_before_the_llm_sees_it():
    """The fused prompt is where skeleton rows used to become 'knowledge'."""
    segs = [{"start": 0.0, "end": 5.0, "text": "我们来看母函数。",
             "visual": FRAME_SKELETON_ONLY}]
    text = bk.build_interleaved_text(segs)
    assert "| 列 | 列 |" not in text
    assert "🖼️" not in text          # nothing to show, so no visual block
    assert "我们来看母函数。" in text


def test_ocr_prompt_no_longer_contains_its_own_skeleton():
    """Regression: the example was the leak."""
    assert "| 列 | 列 |" not in mm.PROMPT_OCR
    assert "| ---" not in mm.PROMPT_OCR


def test_ocr_prompt_offers_an_honest_answer_for_a_blank_frame():
    """Without an allowed empty answer the model invents a table instead."""
    assert "无文字" in mm.PROMPT_OCR
    assert "无文字" in bk.OCR_NO_TEXT


def test_the_empty_answer_is_stripped_even_beside_real_content():
    """Observed in the A/B rerun: the sentinel arrives as an extra *line*.

    The model returned "G(x)=…\\n无文字" — a compliant empty answer glued under
    real content. A whole-string check misses it; a line-wise check does not.
    """
    mixed = "G(x)=x²+2x³\n无文字\n| |\n| --- | --- |"
    assert bk.strip_degenerate_visual(mixed) == "G(x)=x²+2x³"


def test_the_empty_answer_is_also_stripped_inline():
    """And it arrives glued *inside* a line, from the appeal re-read.

    Verbatim from the rebuild: "绕对称轴翻转。 1 2 3 P4 = (1 2 3 2) 无文字 J 2 3 无文字".
    The word only exists because the prompt asks the model to emit it when a
    frame has no text, so it can be removed wherever it appears.
    """
    line = "绕对称轴翻转。 1 2 3 P4 = (1 2 3 2) 无文字 J 2 3 无文字"
    assert bk.strip_degenerate_visual(line) == "绕对称轴翻转。 1 2 3 P4 = (1 2 3 2) J 2 3"
    assert bk.strip_degenerate_visual("（无文字）") == ""


def test_a_frame_that_says_only_the_sentinel_is_blank():
    assert bk.strip_degenerate_visual("无文字\n无文字") == ""


# --------------------------------------------------------------------------
# 2. the frame-description prompt is for any subject, not for piano
# --------------------------------------------------------------------------

# the prompt as shipped before this fix, kept so the guard is tested against
# the text that actually leaked rather than against a paraphrase
OLD_DESC_PROMPT = (
    "请用中文描述这一帧中**可用于学习的教学信息**（不超过40字），按优先级：\n"
    "1) 乐谱/板书/公式/图表上的具体内容（如音名、和弦、拍号、标注）；\n"
    "2) 屏幕文字、字幕、界面上的教学提示；\n"
    "3) 演示的器材或操作步骤。\n"
    "**不要描述人物动作或外观**（如“女士弹琴”“手势讲解”“老师微笑”）——"
    "这些对复习没有帮助。画面里没有可读教学信息时，"
    "就写画面主题（如“钢琴演奏画面，无字幕”）。"
    "只输出描述本身，不要推理过程，不要英文。"
)

# verbatim: the menu text that became the 画面 line in 68/96 notes
LEAKED_DESC = ("乐谱/板书/公式/图表上的具体内容；屏幕文字、字幕、界面上的教学提示；"
               "演示的器材或操作步骤。")


def test_the_leaked_description_is_recognisably_an_echo():
    assert bn.echoes_prompt(LEAKED_DESC, OLD_DESC_PROMPT)


def test_the_shipped_prompt_carries_no_domain_vocabulary():
    for word in ("乐谱", "音名", "和弦", "拍号", "钢琴", "弹琴"):
        assert word not in bn.DESC_PROMPT, f"{word} would re-prime every subject"


def test_the_shipped_prompt_is_not_a_numbered_menu():
    """A numbered priority list is the shape a small VLM copies back."""
    assert "1)" not in bn.DESC_PROMPT
    assert "2)" not in bn.DESC_PROMPT


def test_numbered_content_does_not_trip_the_guard():
    real = "三步法：1) 定义母函数 2) 求系数 3) 求 n 点方案数"
    assert not bn.echoes_prompt(real, bn.DESC_PROMPT)


def test_clean_desc_drops_anything_lifted_from_the_live_prompt():
    """Guarding against the *live* prompt is what survives the next rewording."""
    sentence = "只写画面里真实存在的内容，取最核心的一条"
    assert sentence in bn.DESC_PROMPT
    assert bn.clean_desc("画面：" + sentence) == ""


def test_clean_desc_keeps_a_real_description():
    desc = "板书给出 G(x)=x+x²+…+x⁶，标出 6 点的方案数"
    assert bn.clean_desc("画面：" + desc) == desc


def test_clean_desc_strips_the_label_but_not_the_content():
    assert bn.clean_desc("画面：骰子投掷例子") == "骰子投掷例子"
    assert bn.clean_desc("  ") == ""


# --------------------------------------------------------------------------
# 3. '小标题：' / '标题：' are field labels, not headings
# --------------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("小标题：母函数定义与概念", "母函数定义与概念"),
    ("大标题：容斥原理", "容斥原理"),
    ("标题：幻方", "幻方"),
    ("第一行：视谱能力训练", "视谱能力训练"),
    ("第二行：注意收敛性", "注意收敛性"),
    ("Line 1: Sight-reading drills", "Sight-reading drills"),
    ("Heading: Group action", "Group action"),
])
def test_field_labels_are_stripped_from_section_titles(raw, expected):
    assert bn._strip_line_label(raw) == expected


@pytest.mark.parametrize("raw", [
    "母函数：定义与用途",        # a colon inside a real title is content
    "Polya 定理",               # no label at all
    "容斥原理",
])
def test_real_titles_are_left_alone(raw):
    assert bn._strip_line_label(raw) == raw



# --------------------------------------------------------------------------
# 4. the worked example no longer reaches the document
# --------------------------------------------------------------------------

LEAKED_BULLET = ("- **可靠性** 画面：完整/中立/准确三要素｜"
                 "讲解：合理估计不等于不准确 [01:07]")
TRUNCATED_LEAK = "- **可靠性** 完整/中立/准确三要素｜合理估计不等于不准确 [01:07]"


def test_the_leaked_example_bullet_is_dropped():
    assert bk._strip_echo([LEAKED_BULLET, TRUNCATED_LEAK]) == []


def test_a_real_bullet_is_not_dropped():
    real = "- **母函数** 画面：G(x)=(x+…+x⁶)ᵐ｜讲解：系数决定方案数 [09:11]"
    assert bk._strip_echo([real]) == [real]


# --------------------------------------------------------------------------
# 5. summary.csv is a table, not a log
# --------------------------------------------------------------------------

def _batch_with(tmp_path: Path) -> batch.Batch:
    """A Batch with only the summary machinery wired up — no models, no media."""
    b = object.__new__(batch.Batch)
    b.summary = tmp_path / "summary.csv"
    b._rows = {}
    b._asr_secs = {}
    if not b.summary.exists():
        b._write_summary()
    return b

    b._rows = {}
    b._asr_secs = {}
    if not b.summary.exists():
        b._write_summary()
    return b


def _row(video: str, status: str, run_dir: str = "/runs/a") -> list:
    return [video, "6", status, "63", "0", "23", "0", run_dir]


def test_a_retried_video_keeps_one_row(tmp_path):
    """Measured: 1.1.1 appeared four times as failed/failed/done/done."""
    b = _batch_with(tmp_path)
    for status in ("failed", "failed", "done", "done"):
        b.record(_row("/v/1.1.1.mp4", status))
    lines = [l for l in b.summary.read_text(encoding="utf-8").splitlines() if l]
    assert len(lines) == 2                      # header + one row
    assert lines[-1].split(",")[2] == "done"    # the latest status wins


def test_the_row_matches_the_header_width(tmp_path):
    """The header advertised asr_s that no row ever wrote, so every column
    after it shifted left (notes_s held a path, run_dir was empty)."""
    b = _batch_with(tmp_path)
    b.record(_row("/v/a.mp4", "done"))
    header, row = [l for l in b.summary.read_text(encoding="utf-8").splitlines() if l]
    assert len(row.split(",")) == len(header.split(","))
    assert row.split(",")[-1] == "/runs/a"      # run_dir lands in run_dir


def test_a_short_row_is_refused(tmp_path):
    b = _batch_with(tmp_path)
    with pytest.raises(ValueError):
        b.record(["/v/a.mp4", "6", "done"])


def test_existing_rows_are_preserved_on_load(tmp_path):
    p = tmp_path / "summary.csv"
    p.write_text("video,dur_min,status,asr_s,vlm_s,build_s,notes_s,run_dir\n"
                 "/v/old.mp4,6,done,1,2,3,4,/runs/old\n", encoding="utf-8")
    b = object.__new__(batch.Batch)
    b.summary = p
    b._rows = {}
    b._asr_secs = {}
    b._load_rows()                              # what __init__ does on a rerun
    b.record(_row("/v/new.mp4", "done"))        # must not clobber history
    text = p.read_text(encoding="utf-8")
    assert "/v/old.mp4" in text and "/v/new.mp4" in text



# --------------------------------------------------------------------------
# 6. the model's own placeholder headers, and the numeric-hallucination block
# --------------------------------------------------------------------------

@pytest.mark.parametrize("row", [
    "| 行 | 列 |",              # 12 occurrences across the rebuilt library
    "| 无文字 | 无文字 |",       # 34
    "| ... | ... |",            # 35
    "| -- |",
    "| 无文字",
    "| n | ... | ... |",        # 7.2.3: one variable beside two ellipses
])
def test_model_invented_placeholder_headers_are_dropped(row):
    """The prompt's `| 列 | 列 |` is gone, so the model invents its own header
    for an empty table. Measured on the rebuilt library: three families, 81 rows
    across 16 episodes."""
    assert bk.strip_degenerate_visual(row) == ""


@pytest.mark.parametrize("row", ["| 6 | 5 |", "| 1 | 1 |", "| 15 | 15 |"])
def test_a_real_two_cell_table_is_kept(row):
    assert bk.strip_degenerate_visual(row) == row


def test_long_integers_are_real_mathematics_here():
    """A blanket "7+ digits = noise" rule would delete real content.

    Both of these are genuine slides in the 组合数学 library — the first is 2^64-1,
    the second is the Monster moonshine relation. So the numeric guard targets
    *decimal fractions only*.
    """
    for row in ("h(64)=18446744073709551615", "21493760=21296876+196883+1"):
        assert bk.strip_degenerate_visual(row) == row


def test_a_cluster_of_long_decimals_condemns_the_block():
    """The signature of a decode loop over a frame with no text.

    Measured: 10 of the first 37 rebuilt episodes carried two or more bare
    9-decimal values into 画面要点, next to an invented formula from the same
    loop. The block goes, not just the numbers — but a single such value is
    kept, because one constant can be real.
    """
    block = "P² = (81·265024288)/(8-3)¹ = 336.29\n675.136580833\n710.578608103"
    assert bk.strip_degenerate_visual(block) == ""
    assert bk.strip_degenerate_visual("851.835424072") == "851.835424072"


def test_decimal_noise_that_nobody_said_is_dropped():
    """The leading lines of 画面要点 came from exactly this shape (169 lines)."""
    heard = set(bk._LONG_INT.findall("我们有两粒骰子，掷出6点有5种方法"))
    assert bk._ungrounded_numeric_noise("675.738650933", heard)
    assert bk._ungrounded_numeric_noise("00000000", heard)
    assert bk._ungrounded_numeric_noise("4479.493727783", heard)


def test_the_rule_does_not_reach_formula_shaped_lines():
    """Documented boundary, pinned so nobody assumes more than it does.

    "P² = (81)²85029248 / (8 - 3) = 336.29" is an invented formula with an
    8-digit integer; it has no long decimal and no zero-run, so this rule lets
    it through. Widening the rule to any ungrounded >=6-digit integer would also
    delete 21493760=21296876+196883+1 (real), so the line stays and the
    limitation is reported instead of being papered over.
    """
    heard = set(bk._LONG_INT.findall("我们有两粒骰子，掷出6点有5种方法"))
    assert not bk._ungrounded_numeric_noise(
        "P² = (81)²85029248 / (8 - 3) = 336.29", heard)


def test_a_number_the_lecturer_actually_said_is_kept():
    heard = set(bk._LONG_INT.findall("这个数是 262500"))
    assert not bk._ungrounded_numeric_noise("P² = 81 / (262500 / 99)", heard)


def test_real_big_integers_are_never_touched_by_the_grounding_rule():
    """No long decimal, no zero-run → the rule cannot fire, said or not."""
    for line in ("h(64)=18446744073709551615",
                 "21493760=21296876+196883+1",
                 "| 6 | 5 |"):
        assert not bk._ungrounded_numeric_noise(line, set())


# --------------------------------------------------------------------------
# 7. bullets: no content example — but not example-free either
# --------------------------------------------------------------------------

def test_bullets_prompt_has_no_real_content_to_copy():
    """Regression for the shipped defect: the example was lecture-shaped."""
    assert "可靠性" not in bk.BULLETS_PROMPT_ZH
    assert "合理估计" not in bk.BULLETS_PROMPT_ZH


def test_bullets_prompt_still_shows_what_each_field_holds():
    """Deleting the example entirely was WORSE, not better.

    Measured on 1.1.1 (6 min, same model, same material): with no example the
    model collapsed onto one sentence repeated 12× with a different [mm:ss]
    each time — 1 distinct topic, 4 distinct sentences. With a field-describing
    example: 12 bullets, 3 distinct topics, 12 distinct sentences.
    """
    prompt = bk.BULLETS_PROMPT_ZH
    assert "示例词" in prompt
    assert "画面上的一个事实" in prompt
    assert "讲师补充的一句话" in prompt


def test_a_copied_field_example_is_dropped():
    copied = "- **示例词** 画面：画面上的一个事实｜讲解：讲师补充的一句话 [00:00]"
    assert bk._strip_echo([copied]) == []




# --------------------------------------------------------------------------
# 8. Q&A: chunked per section, with no example to copy
# --------------------------------------------------------------------------

def test_qa_prompt_has_no_worked_example_to_copy():
    """The old example shipped as real cards in 7 documents."""
    assert "协作是成就伟业" not in bk.QA_PROMPT_ZH
    assert "示例" not in bk.QA_PROMPT_ZH
    assert "覆盖" in bk.QA_PROMPT_ZH


def test_qa_is_generated_per_chunk_not_in_one_shot():
    """One shot over a 10k-char transcript yields 2 pairs; per chunk yields 9-10.

    Measured on 3.1.1 and 6.1.1 with the same model and the same instruction, so
    the count here is about the wrapper, not the prompt.
    """
    calls: list[int] = []

    def ask(host, prompt):
        calls.append(len(prompt))
        n = len(calls)
        return f"Q: 问题{n}是什么？\nA: 答案{n}。"

    sub = "\n".join(f"[00:{i // 60:02d}] 第 {i} 句字幕内容，讲一个具体知识点"
                    for i in range(300))
    out = bk.build_qa(ask, "ignored", "INSTR", "字幕", sub, cap=10)
    assert len(calls) > 1, "long material must be split"
    # one canned pair per chunk, so the count tracks the calls, not the cap
    assert sum(1 for ln in out.splitlines() if ln.startswith("Q:")) == len(calls)


def test_repeated_questions_within_one_episode_are_deduped():
    def ask(host, prompt):
        return "Q: 母函数是什么？\nA: 一种计数工具。"

    out = bk.build_qa(ask, "ignored", "INSTR", "字幕",
                      "x" * 4000, cap=10)
    assert out.count("Q:") == 1


def test_statement_shaped_questions_are_dropped():
    """Asked to cover everything, the model also writes declarative filler.

    Verbatim from the rebuilt library (16 of 423 cards): "整数拆分是指将一个正
    整数拆分成若干个正整数之和。" and "这段话描述了置换群 S₃ 的排列结果。" — both
    useless as recall prompts.
    """
    def ask(host, prompt):
        return ("Q: 整数拆分是指将一个正整数拆分成若干个正整数之和。\n"
                "A: 定义如此。\n"
                "Q: 这段话描述了置换群 S₃ 的排列结果。\nA: 是的。\n"
                "Q: 母函数是什么？\nA: 一种计数工具。")

    out = bk.build_qa(ask, "ignored", "INSTR", "字幕", "x" * 4000, cap=10)
    assert out.count("Q:") == 1
    assert "母函数是什么" in out


def test_a_quantity_question_answered_without_a_quantity_is_vacuous():
    """Read from the 30-card sample: all 5 vacuous answers had this shape.

    The teacher deferred ("下节课深入分析") and the model filled the hole with
    "取决于…/通常…/会变化", which no reader can study from.
    """
    assert bk.is_vacuous_answer("小组赛有多少场？", "小组赛通常有若干场，具体取决于安排。")
    assert bk.is_vacuous_answer("图像有多少个？", "数量由着色方案决定，取决于颜色分布。")


def test_a_real_number_keeps_the_card():
    assert not bk.is_vacuous_answer("两色四顶点有多少种方案？", "共有 16 种。")
    # Chinese numerals count: "四种" answers "多少种" as well as "4" does
    assert not bk.is_vacuous_answer("四阶幻方构造方法有哪些？", "共有四种。")


def test_a_non_quantity_question_is_not_judged():
    assert not bk.is_vacuous_answer("汉诺塔问题是什么？", "它是一种递归问题。")


def test_a_bullet_restated_at_another_timestamp_is_dropped():
    """The collapse signature: same sentence, different timestamp each time.

    Plain text dedupe cannot see it, because the strings differ — which is how
    12 copies of one fact reached a rendered document.
    """
    lines = [
        "- **博大** 组合数学是研究生基础理论课 [02:11]",
        "- **博大** 组合数学是研究生基础理论课 [03:24]",
        "- **博大** 组合数学是研究生基础理论课 [05:20]",
        "- **目录** 画面：目录结构｜讲解：章节划分 [01:06]",
    ]
    out = bk._dedupe_bullets(lines)
    assert len(out) == 2
    assert out[0].endswith("[02:11]")     # the first occurrence is kept
    assert "目录" in out[1]


def test_a_legacy_seven_field_row_is_shifted_not_padded():
    """Old rows had 7 fields for an 8-column header: the path sat under notes_s.

    Padding at the end would keep the shift and leave run_dir empty — the very
    symptom being fixed. The missing value is the ASR timing, column 4.
    """
    legacy = ["/v/a.mp4", "6", "done", "12", "23", "45", "/runs/a"]
    out = batch._migrate_row(legacy)
    assert len(out) == len(batch.SUMMARY_COLS)
    assert out[:3] == ["/v/a.mp4", "6", "done"]
    assert out[3] == ""             # asr_s was never recorded
    assert out[4:7] == ["12", "23", "45"]
    assert out[7] == "/runs/a"


def test_a_row_padded_by_the_broken_version_is_shifted_back():
    """The half-fixed shape: 8 fields, but the path sits under notes_s.

    Written by the pad-at-the-end version, so length alone cannot identify it —
    the signature is "last column empty, 7th column looks like a path".
    """
    padded = ["/v/a.mp4", "6", "done", "12", "23", "45", "/runs/a", ""]
    out = batch._migrate_row(padded)
    assert len(out) == len(batch.SUMMARY_COLS)
    assert out[3] == ""             # asr_s unknown
    assert out[4:7] == ["12", "23", "45"]
    assert out[7] == "/runs/a"


def test_a_current_row_is_left_alone():
    good = ["/v/a.mp4", "6", "done", "19", "102", "0", "12", "/runs/a"]
    assert batch._migrate_row(good) == good



def test_distinct_bullets_on_the_same_topic_survive():
    lines = [
        "- **母函数** 画面：G(x) 定义｜讲解：系数即方案数 [09:11]",
        "- **母函数** 画面：形式幂级数｜讲解：不关心收敛性 [10:08]",
    ]
    assert len(bk._dedupe_bullets(lines)) == 2

