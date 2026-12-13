#!/usr/bin/env bash
# asr_qwen_tokenplan.sh — run the Bailian / Qwen ASR flash backend without
# exporting a key by hand in every shell.
#
# Resolves the TOKEN PLAN credential from the Bailian CLI config
# (~/.bailian/config.json) unless the target env var is already set, then
# invokes asr_caption.py --backend qwen-asr. The key travels in the environment
# only — never in argv, never in a log line.
#
# Token-plan billing is the default. The metered pay-as-you-go workspace key is
# refused unless BAILIAN_ALLOW_PAYG=1 is set, so a subscription workflow cannot
# silently start charging the Aliyun account.
#
# Usage (absolute paths at call time, per the skill's runtime rules):
#   bash /absolute/path/to/video2knowledge/scripts/asr_qwen_tokenplan.sh \
#        --video /abs/in.mp4 --out-dir /abs/runs/lecture --language zh
#
# Env overrides:
#   ASR_API_KEY_ENV      env var name to populate        (default DASHSCOPE_API_KEY)
#   BAILIAN_ASR_PROFILE  token-plan | workspace          (default token-plan;
#                        workspace needs BAILIAN_ALLOW_PAYG=1 — metered)
#   BAILIAN_CONFIG       path to the Bailian config      (default ~/.bailian/config.json)
#   ASR_API_MODEL        ASR model id   (default qwen-audio-3.0-asr-flash)
#   V2K_ASR_CHUNK_SEC    chunk length   (default 30)
#   V2K_ASR_CONCURRENCY  parallel chunks (default 4)
#
# The remaining arguments are passed straight to asr_caption.py; --backend and
# --api-key-env are set here on purpose.
set -euo pipefail

SKILL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$SKILL_ROOT/.venv/bin/python"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3 || true)"
fi
if [ -z "${PY:-}" ]; then
  echo "[err] no Python interpreter found (looked in $SKILL_ROOT/.venv and PATH)" >&2
  exit 3
fi

KEY_ENV="${ASR_API_KEY_ENV:-DASHSCOPE_API_KEY}"

if [ -z "${!KEY_ENV:-}" ]; then
  # Read the resolver's `export` lines without echoing them to stdout/stderr.
  resolved="$("$PY" "$SKILL_ROOT/scripts/bailian_key.py" --env-name "$KEY_ENV")"
  eval "$resolved"
  unset resolved
fi

if [ -z "${!KEY_ENV:-}" ]; then
  echo "[err] no Bailian credential: set $KEY_ENV or run \`bl auth login\`" >&2
  exit 3
fi

exec "$PY" "$SKILL_ROOT/scripts/asr_caption.py" \
  --backend qwen-asr --api-key-env "$KEY_ENV" "$@"