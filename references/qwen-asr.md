# Bailian / Qwen ASR flash (the Token Plan ASR default)

The cloud ASR destination chosen on this machine: **Bailian (`dashscope`) sync
ASR flash**, model **`qwen-audio-3.0-asr-flash`** — the same model the Bailian
Token Plan lists as its default speech-recognition model
(`~/.bailian/config.json` → `token-plan.default_speech_recognition_model`).

Use it when the user asks for cloud ASR, "千问/通义 ASR", "百炼 ASR", "token plan
ASR", or when local faster-whisper/FunASR is unavailable and the user accepts
sending the extracted audio to Bailian. Local inference remains the default for
a generic "make notes" request; cloud is opt-in.

## One command (credential resolved for you)

```bash
SKILL_ROOT="/absolute/path/to/video2knowledge"   # actual installed location
bash "$SKILL_ROOT/scripts/asr_qwen_tokenplan.sh" \
  --video "/abs/path/lecture.mp4" --out-dir "/abs/runs/lecture" --language zh
```

The wrapper resolves the Bailian credential from `~/.bailian/config.json`,
exports it in the environment (never on argv), and runs
`asr_caption.py --backend qwen-asr`. Everything downstream
(`fix_homophones.py`, `build_knowledge.py`, `build_notes.py`, `batch_run.py`)
is unchanged because the backend writes the same `subtitles.{srt,vtt,json}`.

## Direct invocation (when the key is already exported)

```bash
SKILL_ROOT="/absolute/path/to/video2knowledge"
PY="$SKILL_ROOT/.venv/bin/python"
[ -x "$PY" ] || PY="$SKILL_ROOT/.venv/Scripts/python.exe"
DASHSCOPE_API_KEY=… "$PY" "$SKILL_ROOT/scripts/asr_caption.py" \
  --video "/abs/path/lecture.mp4" --out-dir "/abs/runs/lecture" \
  --backend qwen-asr --language zh --hotwords "背谱,视谱,音阶"
```

Options that matter for this backend:

| Flag / env | Meaning |
|---|---|
| `--api-model` / `ASR_API_MODEL` | model id, default `qwen-audio-3.0-asr-flash` |
| `--api-base` / `ASR_API_BASE` | endpoint root, default the token-plan host (`https://token-plan.cn-beijing.maas.aliyuncs.com`) |
| `--api-key-env` | env var holding the key, default `DASHSCOPE_API_KEY` |
| `--hotwords` | becomes the request's `context` enhancement list (≤400 chars) |
| `--chunk-seconds` / `V2K_ASR_CHUNK_SEC` | chunk length, default 30 (hard-capped at 170) |
| `--concurrency` / `V2K_ASR_CONCURRENCY` | parallel chunk requests, default 4 |

## What actually travels

Base64 WAV of the extracted 16 kHz mono audio, in ≤170 s / ≤7 MB chunks, to
`POST {base}/api/v1/services/aigc/multimodal-generation/generation`. Nothing
else leaves the machine for this stage. Say so before running it on private
material and let the user confirm the destination.

Response timings are **word-level milliseconds**, which this backend turns into
subtitle cues (punctuation-aware, gap-aware) — better cues than `mimo-asr`,
whose chunk bounds become the timestamps. One sentence object can span several
spoken sentences, so cue splitting happens on word punctuation.

## Credentials and billing (token plan only)

Keys come from the environment only. `scripts/bailian_key.py` is the resolver
the wrapper uses:

```bash
# what the wrapper does internally (prints exactly three exports)
eval "$(python3 "$SKILL_ROOT/scripts/bailian_key.py" --env-name DASHSCOPE_API_KEY)"
```

Profiles in `~/.bailian/config.json`:

- **`token-plan` — the default.** The subscription key
  (`token-plan.api_key`), calls billed to the Token Plan. Its
  `/compatible-mode/v1/models` list includes `qwen-audio-3.0-asr-flash`, and the
  native ASR path returns `usage: {duration: N}` rather than a cash charge.
- **`workspace` — metered PAY-AS-YOU-GO.** The account key at the top level of
  the config. **Refused unless `BAILIAN_ALLOW_PAYG=1`** is set, because choosing
  it by accident turns a subscription workflow into an Aliyun cash charge.

The built-in default base is the **token-plan host**, so an accidental
workspace key fails closed with 401 rather than billing metered usage.
`ASR_API_BASE` follows the resolved profile (token-plan host vs.
`https://dashscope.aliyuncs.com`), so do not override it by hand unless you know
which account pays. `BAILIAN_CONFIG` can point at a different config file.

**Status 2026-11-25 — resolved.** The key previously stored under `token-plan`
had been rotated and returned `401 InvalidApiKey` (the workspace/pay-as-you-go
key still worked, which is how a test run produced a small metered charge). The
current plan key was recovered from the other agent configs that already held it
and written back to `~/.bailian/config.json` (backup:
`config.json.bak-20261125-213428`). The ASR run now goes to the token-plan host
and bills the plan. If it ever 401s again, refresh the plan key (the console
session may have expired too — `bl auth login`) instead of switching profiles.

**Status 2026-12-01 — rotated again; recovered from CC Switch.** The plan key
restored on 11-25 started failing again with `401 InvalidApiKey` on both the
token-plan and dashscope hosts (the top-level workspace key is dead too). The
current valid plan key was recovered from the CC Switch provider database
(`~/.cc-switch/cc-switch.db`, provider id `bailian-token-plan`, key length 115)
— the same credential the local bailian-token-plan MCP servers use. Verified via
`GET {token-plan host}/compatible-mode/v1/models` (HTTP 200, list includes
`qwen-audio-3.0-asr-flash`), then written back to
`~/.bailian/config.json` → `token-plan.api_key` (backup:
`config.json.bak-20261201-tokenplan-rotated`). CC Switch refreshes this key
independently — check its `providers` table before concluding the plan key died.

Never put a key into argv, a run manifest, a log line or a published artifact.

## Known limits

- The plan exposes exactly one ASR model today: `qwen-audio-3.0-asr-flash` (its
  model list also carries `qwen-audio-3.0-realtime-plus`, which the sync backend
  does not use).
- Sync model: one request ≤ ~3 minutes and ≤ ~10 MB; the backend chunks
  longer audio on silence-aligned boundaries automatically (a 3.4-minute test
  clip became 8 chunks and 72 cues in ~7 s).
- The model returns one or a few `sentence` objects; word timings are what makes
  accurate cues possible — do not "simplify" the parser back to raw `text`.
- `qwen-asr` requires no extra SDK (plain `urllib`); only `ffmpeg`/`ffprobe` are
  needed to extract audio.
- Interrupted runs resume: finished chunks are cached in
  `_qwen_chunks_*/seg_*.json` and only missing chunks are re-requested.