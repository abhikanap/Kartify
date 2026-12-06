"""One prompt -> one `codex exec` call, billed to your ChatGPT subscription. Used by direct mode and by the bridge.

No credential is read here: the CLI keeps its own sign-in (~/.codex/auth.json). API-key variables are removed from the
child process so every call uses the subscription. Each call is ephemeral, read-only and runs in an empty temp dir.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from kartify import config as C

CODEX_HOME = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
_KEY_VARS = ("OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_LEARNER_KEY", "OPENAI_API_BASE", "OPENAI_BASE_URL")
_APP_BINARY = "/Applications/Codex.app/Contents/Resources/codex"

# Codex is an agent. Here it must behave like a plain model, so every prompt starts with this.
PREAMBLE = ("You are being used as a plain language model inside an application. Do not run shell commands, read or "
            "write files, browse, or call any tool. Answer only from the text below, in the exact output format "
            "requested.\n\n")


class CodexError(RuntimeError):
    pass


def _child_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in _KEY_VARS}
    parts = env.get("PATH", "").split(os.pathsep)
    for folder in ("/opt/homebrew/bin", "/usr/local/bin", str(Path.home() / ".local/bin")):
        if Path(folder).is_dir() and folder not in parts:
            parts.append(folder)          # the Homebrew codex is a Node script; IDE kernels often miss this dir
    env["PATH"] = os.pathsep.join(parts)
    return env


ENV = _child_env()
BINARY = shutil.which("codex", path=ENV["PATH"]) or (_APP_BINARY if Path(_APP_BINARY).exists() else None)
_RESOLVED: dict = {}
_LOCK = threading.Lock()


def available() -> bool:
    return BINARY is not None


def status() -> dict:
    """CLI version and sign-in METHOD (never a token)."""
    info = {"installed": available(), "version": "", "login": "", "ok": False, "model": _RESOLVED.get("model", "")}
    if not available():
        info["login"] = "Codex CLI not installed"
        return info
    try:
        info["version"] = subprocess.run([BINARY, "--version"], capture_output=True, text=True, env=ENV,
                                         timeout=20).stdout.strip()
        out = subprocess.run([BINARY, "login", "status"], capture_output=True, text=True, env=ENV, timeout=20)
        msg = (out.stdout + out.stderr).strip()
        info["login"] = msg.splitlines()[-1] if msg else "?"
        info["ok"] = out.returncode == 0 and "ChatGPT" in msg
    except (OSError, subprocess.TimeoutExpired) as exc:
        info["login"] = f"unavailable: {exc}"
    return info


def resolve_model() -> str:
    """Probe once per process: the configured model, then each fallback (a ChatGPT sign-in refuses some models).
    The user's Codex config is never edited; a fallback is passed with `-m` for these calls only."""
    with _LOCK:
        if _RESOLVED:
            return _RESOLVED["model"]
        last = None
        for candidate in [None] + C.CODEX_MODEL_FALLBACKS:
            args = ["-m", candidate] if candidate else []
            try:
                _exec("Reply with the single word: ok", None, args, C.CODEX_TIMEOUT_S)
                _RESOLVED.update(model=candidate or "codex-default", args=args)
                return _RESOLVED["model"]
            except CodexError as exc:
                last = exc
                if "not supported" in str(exc) or "model_not_found" in str(exc):
                    continue
                raise
        raise CodexError(f"No usable Codex model: {last}")


def run(prompt: str, schema: dict | None = None, timeout: int | None = None) -> dict:
    """Returns {"text", "usage": {input_tokens, cached_input_tokens, output_tokens, reasoning_output_tokens},
    "seconds", "model", "agent_items"}. With a schema, "text" is JSON matching it (codex --output-schema)."""
    if not available():
        raise CodexError("Codex CLI not installed (brew install codex) - or set KARTIFY_LLM_MODE=openai")
    resolve_model()
    t0 = time.time()
    text, usage, items = _exec(PREAMBLE + prompt, schema, _RESOLVED["args"], timeout or C.CODEX_TIMEOUT_S)
    return {"text": text, "usage": usage, "seconds": round(time.time() - t0, 2), "model": _RESOLVED["model"],
            "agent_items": items}


def _exec(prompt: str, schema: dict | None, model_args: list, timeout: int):
    with tempfile.TemporaryDirectory(prefix="kartify-codex-") as tmp:
        cmd = [BINARY, "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only", "--color", "never",
               "--json", "-C", tmp, "-c", f'model_reasoning_effort="{C.CODEX_REASONING_EFFORT}"']
        if (CODEX_HOME / f"{C.CODEX_PROFILE}.config.toml").exists():
            cmd += ["-p", C.CODEX_PROFILE]
        cmd += model_args
        if schema:
            path = Path(tmp) / "schema.json"
            path.write_text(json.dumps(schema), encoding="utf-8")
            cmd += ["--output-schema", str(path)]
        cmd.append("-")                                   # prompt on stdin, never on the command line
        try:
            proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout, env=ENV)
        except subprocess.TimeoutExpired:
            raise CodexError(f"Codex call timed out after {timeout}s") from None
    final, usage, items, errors = None, {}, [], []
    for line in proc.stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        etype, item = event.get("type"), event.get("item") or {}
        if etype == "item.completed":
            if item.get("type") == "agent_message":
                final = item.get("text")
            elif item.get("type") != "reasoning":
                items.append(item.get("type", "?"))
        elif etype == "turn.completed":
            usage = event.get("usage") or {}
        elif etype in ("error", "turn.failed"):
            errors.append(json.dumps(event)[:400])
    if proc.returncode != 0 or final is None:
        detail = " | ".join(errors) or proc.stderr.strip()[-1200:] or "no details"
        raise CodexError(f"Codex CLI failed (exit {proc.returncode}): {detail}")
    usage = {k: int(usage.get(k, 0) or 0) for k in
             ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")}
    return final, usage, items
