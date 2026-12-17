# Output mapping and completion checks

## Pick outputs deliberately

| Requested result | Script / option | Files to check |
|---|---|---|
| Speech transcript | ASR backend | `subtitles.json`, `.srt`, `.vtt` |
| On-screen OCR / visual captions | `mm_caption.py` | `captions.json`, `.srt`, `frames/` |
| Knowledge notes | `build_knowledge.py --format html` | `knowledge.md`, `knowledge.html` |
| Study questions | `build_knowledge.py --format csv` | `cards.csv` |
| Anki deck | `gen_apkg.py` after CSV validation | `cards.apkg` |
| Illustrated notes | `build_notes.py` with frames | `notes.md`, `notes-distilled.md`, `notes.html` |
| Knowledge DOCX/PDF | explicit `--format docx` / `pdf` | `knowledge.docx` / `.pdf` |
| Illustrated DOCX/PDF | `build_notes.py --docx --pdf` | full and distilled `.docx` / `.pdf` |

`build_knowledge.py --format all` includes knowledge Markdown/HTML/CSV and
attempts office exports when libraries are available. It does NOT run
`build_notes.py` or `gen_apkg.py`. Those require separate commands.

Markdown illustrated notes need their relative frame files; share the containing
folder or use self-contained `notes.html`. The distilled Markdown omits narrator
quotations; there is no separate distilled HTML output. Visual-only notes can
legitimately have no narration or cards.

## Schemas and Anki identity

JSON ingestion accepts a list of `{start,end,text}` or an object with a
`segments` / `captions` list. ASR timestamps refer to speech; visual-caption
timestamps refer to sampled screen states. Never interchange those descriptions.
CSV columns are `question,answer,tags,timestamp,source`; inspect questions and
answers for actual source support, not only row count.

Question deduplication normalizes punctuation, whitespace and case. It does not
perform semantic paraphrase matching; differently worded duplicates may remain.
The `timestamp` column is not guaranteed to be populated for every model's QA.

Anki uses model ID `1830540287`, a name-hashed deck ID and a GUID derived from
deck name, source ID, timestamp and question. Row reordering/insertion and answer
edits do not change existing identity. Questions or timestamps that change can
create new notes. The default manual source ID is the absolute CSV path; use an
explicit stable ID to preserve identity after moving directories/machines:

```bash
"$PY" "$SKILL_ROOT/scripts/gen_apkg.py" --csv "$OUT/cards.csv" --out "$OUT/cards.apkg" --deck "My course" --source-id "course/lecture-01"
```

Use the same source ID for repeated exports of the SAME video, and different IDs
for different videos. Batch exports use the relative video path automatically.
The v1.9.0 scheme differs from older positional GUIDs: existing old decks require
manual migration and a first upgraded import may create duplicates. Do not
promise automatic migration or claim this prevents every kind of duplication.

## Rendering and optional formats

`knowledge.html` is a minimal Markdown renderer, not a full table/math/player
renderer. Its timestamp links currently target `#t-mm:ss` fragments without
matching generated targets or an embedded video player. Treat them as timestamp
text; do not promise clickable playback or working section navigation.
`notes.html` embeds frame images and has no player integration either.

For local illustrated notes, `--lang en` changes narration-derived headings/notes,
not the hardcoded Chinese VLM frame-description prompt. Omit `--describe-frames`
for English-only output, or explicitly report bilingual captions. Preserve
formula/table screenshots and OCR; minimal HTML is not full mathematical typesetting.

DOCX/PDF use `python-docx` / `fpdf2`. Chinese PDF also needs a supported system
font (Linux example: `fonts-wqy-microhei`) or `V2K_PDF_FONT`. Missing libraries
may cause warnings/skipped exports; a missing font can abort PDF generation.
Use Markdown/HTML as the baseline and report missing requested office outputs.

## Interpret status and validate content

| State | Interpretation | Deliver as |
|---|---|---|
| Valid requested artifacts, source samples checked | expected completion | complete, with limits stated |
| `build_knowledge.py` exit 4 / fallback markers | text inference degraded | partial / incomplete |
| Empty or low-information speech | no basis for spoken knowledge | no-speech; offer visual notes |
| Notes without a reachable model | frames/raw excerpts may still exist | partial when semantic notes were requested |
| Missing optional requested export | format not delivered | partial; list the missing format |
| Batch exit 1 | at least one selected video failed | partial; list failures and resume command |

`knowledge_doc_status()` classifies analysis and transcript information; it does
not prove a model registry contains working weights. Empty-speech builds can
write explicitly labelled placeholder documents, but must not fabricate facts or
cards. `is_degraded()` inspects the analysis/fallback marker, not the model list.

Before delivery, parse/check requested files and meaningful transcript segments;
compare beginning/middle/end samples with source evidence. Check missing images,
degraded markers and card questions. Use reviewed golden-set recall only as a
diagnostic: finding a keyword in raw quotations does not prove accurate synthesis.

Report: complete/partial/blocked; artifact paths/links; selected route and actual
models/backends; local/cloud destination and data; missing outputs/degradation;
exact resume command when needed. Read [batch-resume.md](batch-resume.md) for
checkpoint hashes versus the optional readable audit manifest.

### Check timestamps in a corpus

Run `python3 scripts/verify_corpus.py CORPUS_ROOT report.json` from the repository
root. Choose the root so each episode has `CORPUS_ROOT/*/*/subtitles.json`.
The gate checks speech and optional visual captions (`captions.json`) against
`0 <= start < end <= duration`. Each `[mm:ss]` or `[h:mm:ss]` in `knowledge.md`
must point **before** the end of the media. Total minutes can exceed 59.

The gate first reads the episode's `source.json` (`format.duration` from ffprobe),
then the duration saved in `frames/frames.json`, then tries ffprobe on the
local video named in that manifest. Otherwise
it uses the declared `subtitles.json` duration unless `asr_engine.txt` identifies
FunASR, which records the last utterance's end. For a standalone FunASR build,
save the original media duration alongside the subtitles before verifying:

```bash
ffprobe -v error -show_entries format=duration -of json "$VIDEO" > "$OUT/source.json"
```

Exit 1 indicates a failed check. The report groups failing episodes in `fails`.
Each `timing` entry gives the duration, its source and individual issues with
one-based subtitle indices or Markdown lines and columns. A missing duration
alone leaves the exit code unchanged. Require both `passed` and an empty
`unverified_duration` list to confirm full time-bound coverage.

In interval mode each frame's `time_source` identifies the input presentation
timestamp (`source_pts`) or an estimate (`estimated`) when the installed FFmpeg
cannot map output images to valid input timestamps. Dedup mode keeps its existing
sampling clock. After OCR and recovery, the last retained caption ends at the
media duration. Its `frame_file` identifies the image relative to the captions
directory, including candidates recovered from the dedup pass.

### Review board evidence and cards

After alignment, `segments[].visual_index` points into `visual_blocks` (zero-based).
Blocks with `matched: false` appear separately in the knowledge document with
their own times and unverified OCR. Keep the frame directory with the run so
Markdown and HTML links to original images continue to work. Older outputs
without a frame path require a unique exact timestamp in the frame manifest.

When explicit math claims are present, `build_knowledge.py` writes
`math_review.json`. It records evidence by source, question, condition and role,
conflicts with frame times, zero-based indices in the original QA list
(`blocked_rows`) and withheld question/answer pairs (`blocked_cards`). Keep
this file private with the source material. Disputed answers are marked for
review in the document and omitted from the CSV. When exporting `cards.csv`,
`gen_apkg.py` also skips exact withheld pairs from the adjacent review file.

`verify_corpus.py` fails on `math_conflict`, including pending reviews after
cards have been withheld. The report's `card_rows` are one-based data rows
in the current CSV, excluding the header. For per-card diagnostics run
`python3 scripts/card_grounding.py CORPUS_ROOT cards-report.json` and inspect
`math_conflicts`. Check the original image and narration, correct the evidence
or answer, rebuild the document and cards together, then rerun verification.

These rules cover simple numeric and linear equalities, selected structural
changes (signs, indices, complements and matrix order), explicit option marks
and some conditional statements. Without exercise labels, claims can share
a scope until a question boundary is recognized. Ambiguous unlabelled claims
among multiple numbered exercises can be skipped. A clean report cannot
establish mathematical correctness or OCR accuracy.
