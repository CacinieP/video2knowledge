#!/usr/bin/env python3
"""bailian_key.py — resolve a Bailian credential WITHOUT printing it into logs.

Used by `scripts/asr_qwen_tokenplan.sh` so an agent can run the Qwen ASR backend
without the user exporting a key by hand, while keeping the key out of argv, out
of shell history, and out of every command line that echoes the invocation.

Source of truth: the user's existing Bailian CLI config (`~/.bailian/config.json`,
override with $BAILIAN_CONFIG). Two profiles exist there:

  • token-plan (DEFAULT) — the Token Plan subscription key (`token-plan.api_key`).
                           ASR calls are covered by the plan. Verified working
                           2026-11-25 against qwen-audio-3.0-asr-flash.
  • workspace            — the account/workspace key (`api_key` at the top
                           level). This one is metered PAY-AS-YOU-GO: it bills
                           the Aliyun account per request. It is therefore
                           REFUSED unless BAILIAN_ALLOW_PAYG=1 is set
                           explicitly, because one wrong default silently turns
                           a subscription workflow into a cash charge.

Output is shell code to `eval`, e.g.:

    eval "$(python3 scripts/bailian_key.py --env-name DASHSCOPE_API_KEY)"

It contains the key, so it must never be logged. This script prints nothing if
the target environment variable is already set (the operator's own export wins).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

DEFAULT_CONFIG = Path(os.path.expanduser("~/.bailian/config.json"))
DASHSCOPE_ROOT = "https://dashscope.aliyuncs.com"
PROFILES = ("token-plan", "workspace")
DEFAULT_PROFILE = "token-plan"


class ResolveError(RuntimeError):
    pass


def _load_config(path: Path) -> dict:
    if not path.is_file():
        raise ResolveError(
            f"no Bailian config at {path}; run `bl auth login` (or set the key "
            f"environment variable directly)")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        raise ResolveError(f"cannot parse {path}: {type(e).__name__}") from e


def resolve(config: dict, profile: str) -> tuple[str, str]:
    """Return (api_key, api_base) for the requested profile."""
    if profile == "token-plan":
        block = config.get("token-plan") or {}
        key = (block.get("api_key") or "").strip()
        base = (block.get("base_url") or "").strip() or DASHSCOPE_ROOT
        if not key:
            raise ResolveError("profile 'token-plan' has no api_key in the "
                               "Bailian config")
        return key, base.rstrip("/")
    # workspace = metered pay-as-you-go. Never selected by accident.
    if os.environ.get("BAILIAN_ALLOW_PAYG") != "1":
        raise ResolveError(
            "profile 'workspace' is PAY-AS-YOU-GO metered and is refused by "
            "default; use the token-plan profile (the default), or set "
            "BAILIAN_ALLOW_PAYG=1 if metered billing is really intended")
    key = (config.get("api_key") or "").strip()
    if not key:
        raise ResolveError("the Bailian config has no workspace api_key; run "
                           "`bl auth login` or export the key")
    # The ASR endpoint lives at the DashScope root, not at the workspace-scoped
    # model gateway host that `base_url` may hold; the root is verified working.
    return key, DASHSCOPE_ROOT


def ensure_env(env_name: str = "DASHSCOPE_API_KEY",
               profile: str | None = None,
               config: Path | None = None) -> tuple[bool, str]:
    """Populate `env_name` in this process from the Bailian config.

    Returns (ok, detail). `detail` is the profile name on success, or the reason
    on failure — never the key. Callers pass it to a log line; the key itself
    only ever lives in the environment of the process that will use it.
    """
    if os.environ.get(env_name):
        return True, "already set in the environment"
    profile = profile or os.environ.get("BAILIAN_ASR_PROFILE") or DEFAULT_PROFILE
    cfg = config or Path(os.environ.get("BAILIAN_CONFIG") or DEFAULT_CONFIG)
    try:
        key, base = resolve(_load_config(cfg), profile)
    except ResolveError as e:
        return False, str(e)
    if not key.startswith("sk-"):
        return False, (f"the credential in profile '{profile}' does not look "
                       f"like a Bailian API key")
    os.environ[env_name] = key
    os.environ.setdefault("ASR_API_BASE", base)
    os.environ["ASR_BAILIAN_PROFILE"] = profile
    return True, profile


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env-name", default="DASHSCOPE_API_KEY",
                    help="environment variable to populate (default %(default)s)")
    ap.add_argument("--profile", choices=PROFILES,
                    default=os.environ.get("BAILIAN_ASR_PROFILE") or DEFAULT_PROFILE,
                    help="which stored credential to use (default token-plan, or "
                         "$BAILIAN_ASR_PROFILE; 'workspace' is metered pay-as-you-go "
                         "and needs BAILIAN_ALLOW_PAYG=1)")
    ap.add_argument("--config", type=Path,
                    default=Path(os.environ.get("BAILIAN_CONFIG") or DEFAULT_CONFIG),
                    help="Bailian CLI config path (default ~/.bailian/config.json)")
    ap.add_argument("--print-config-path", action="store_true",
                    help="diagnostic: print the resolved config path and exit")
    a = ap.parse_args(argv)

    if a.print_config_path:
        print(a.config)
        return 0
    if os.environ.get(a.env_name):
        return 0  # an operator export already wins; emit nothing

    try:
        key, base = resolve(_load_config(a.config), a.profile)
    except ResolveError as e:
        # The message must never quote the key (there may be no key to quote),
        # but it should name the variable the caller can export instead.
        print(f"[err] {e}\n[hint] export {a.env_name}=<your key>",
              file=sys.stderr)
        return 2
    if not key.startswith("sk-"):
        print(f"[err] the credential in profile '{a.profile}' does not look like "
              f"a Bailian API key (expected a sk- prefix)", file=sys.stderr)
        return 2

    # stdout is consumed by `eval`; keep it to exactly two exports. q() makes it
    # safe for any character without breaking the shell.
    print(f"export {a.env_name}={shlex.quote(key)}")
    print(f"export ASR_API_BASE={shlex.quote(base)}")
    print(f"export ASR_BAILIAN_PROFILE={shlex.quote(a.profile)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())