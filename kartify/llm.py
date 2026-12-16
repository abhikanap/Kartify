"""Model access for every sub-agent, behind one call: `LLM.call(role, node, purpose, prompt, schema)`.

The ROLE picks the gateway endpoint (router / responder / critic), so the gateway can give each role its own model,
guardrails and budget. Every call returns an LLMCall with the prompt, schema, response, token usage, timing, retries
and errors, and is recorded as an MLflow LLM span (with a traceparent header, so the gateway links its trace to ours).
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from kartify import codex_cli, config as C, embedded_mlflow, tracking
from kartify.logging_setup import get_logger, preview

log = get_logger("kartify.llm")

SYSTEM = ("You are a component of Kartify's customer-support system. Follow the instructions exactly and reply only "
          "in the requested JSON format.")


class LLMError(RuntimeError):
    """The model could not produce a usable answer (network, auth, timeout, budget, bad JSON)."""


class GuardrailBlocked(LLMError):
    """An AI Gateway guardrail refused the request or the response."""

    def __init__(self, guardrail: str, rationale: str):
        self.guardrail, self.rationale = guardrail, rationale
        super().__init__(f"Guardrail '{guardrail}' blocked: {rationale}")


@dataclass
class LLMCall:
    call_id: str
    role: str
    node: str
    purpose: str
    mode: str = ""
    endpoint: str = ""
    model: str = ""
    prompt: str = ""
    schema_name: str = ""
    schema: dict | None = None
    started_at: str = ""
    duration_s: float = 0.0
    attempts: int = 0
    ok: bool = False
    http_status: int | None = None
    response_text: str = ""
    parsed: Any = None
    usage: dict = field(default_factory=dict)
    error: str = ""
    guardrail: str = ""                 # name of the gateway guardrail that blocked, if any
    gateway_caller: str = ""            # links this call to its gateway trace (metadata mlflow.gateway.caller)

    def record(self) -> dict:
        d = asdict(self)
        if not C.LOG_FULL_PROMPTS:
            d["prompt"] = preview(self.prompt, 400)
        return d


def _messages(prompt: str, user_text: str | None) -> list[dict]:
    if user_text is None:
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    return [{"role": "system", "content": SYSTEM + "\n\n" + prompt}, {"role": "user", "content": user_text}]


# ── Mode resolution ───────────────────────────────────────────────────────────────────────────────────────────
_MODE: dict = {}
_LOCK = threading.Lock()


def _gateway_ready() -> bool:
    if not C.MLFLOW_TRACKING_URI:
        return False
    if embedded_mlflow.status()["state"] != "off" and embedded_mlflow.gateway_status()["state"] != "ready":
        return False
    try:
        url = C.MLFLOW_TRACKING_URI.rstrip("/") + "/api/3.0/mlflow/gateway/endpoints/list"
        with urllib.request.urlopen(url, timeout=4) as r:
            names = {e.get("name") for e in json.loads(r.read() or b"{}").get("endpoints", [])}
        return C.ENDPOINTS["router"] in names and C.ENDPOINTS["responder"] in names
    except Exception:
        return False


def mode() -> str:
    """auto -> gateway (MLflow gateway with our endpoints) -> codex (CLI) -> openai (API key) -> none."""
    with _LOCK:
        if "mode" not in _MODE:
            m = C.LLM_MODE
            if m == "auto":
                if _gateway_ready():
                    m = "gateway"
                elif codex_cli.available():
                    m = "codex"
                elif C.openai_key():
                    m = "openai"
                else:
                    m = "none"
            _MODE["mode"] = m
            log.info("LLM mode: %s", m)
        return _MODE["mode"]


def reset_mode():
    with _LOCK:
        _MODE.clear()


def describe() -> dict:
    m = mode()
    info = {"mode": m, "guardrails": "gateway" if m == "gateway" else "local"}
    if m == "gateway":
        info.update(target=C.MLFLOW_TRACKING_URI, endpoints=C.ENDPOINTS)
    elif m == "codex":
        info.update(target="codex exec (ChatGPT subscription)", model=codex_cli._RESOLVED.get("model", "probe on first call"))
    elif m == "openai":
        info.update(target=C.OPENAI_BASE_URL, model=C.OPENAI_MODEL)
    return info


def check_openai() -> str:
    """Does the API accept our key? ok | no_key | rejected | unreachable | unknown. Lists the models, so it costs nothing."""
    key = C.openai_key()
    if not key:
        return "no_key"
    req = urllib.request.Request(C.OPENAI_BASE_URL + "/models", headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=5):
            return "ok"
    except urllib.error.HTTPError as e:
        # 403 can mean a restricted key that may still chat, and some proxies have no /models: not proof of a bad key.
        return "rejected" if e.code == 401 else "unknown"
    except Exception as e:                                   # never log the exception text: it can quote the header
        log.warning("OpenAI check failed: %s", type(e).__name__)
        return "unreachable"


def local_guard_on() -> bool:
    if C.LOCAL_GUARD == "on":
        return True
    if C.LOCAL_GUARD == "off":
        return False
    return mode() != "gateway"


# ── The call ──────────────────────────────────────────────────────────────────────────────────────────────────
class LLM:
    def call(self, role: str, node: str, purpose: str, prompt: str, schema: dict | None = None,
             schema_name: str = "reply", sink: list | None = None, run_id: str = "-", user_text: str | None = None) -> LLMCall:
        """`prompt` = the application's instructions. `user_text`, when given, is the customer's own words and travels
        as the only USER message, so a gateway input guardrail judges the customer, not our instructions."""
        m = mode()
        call = LLMCall(call_id=uuid.uuid4().hex[:8], role=role, node=node, purpose=purpose, mode=m,
                       endpoint=C.ENDPOINTS.get(role, "") if m == "gateway" else "", prompt=prompt,
                       schema_name=schema_name, schema=schema,
                       started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        messages = _messages(prompt, user_text)
        call.prompt = "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in messages)
        extra = {"run_id": run_id}
        t0 = time.perf_counter()
        with tracking.span(f"llm.{role}.{purpose}", "LLM",
                           inputs={"messages": messages, "response_schema": schema_name},
                           attributes={"kartify.role": role, "kartify.mode": m, "kartify.endpoint": call.endpoint}) as sp:
            try:
                for attempt in range(1, C.LLM_RETRIES + 2):
                    call.attempts = attempt
                    log.info("→ llm %s/%s role=%s mode=%s call=%s try=%d chars=%d", node, purpose, role, m,
                             call.call_id, attempt, len(prompt), extra=extra)
                    try:
                        self._dispatch(call, messages, schema)
                        break
                    except GuardrailBlocked:
                        raise
                    except LLMError as exc:
                        if (call.mode == "gateway" and "URLError" in str(exc) and C.openai_key()
                                and embedded_mlflow.status()["state"] != "off"):
                            log.warning("AI Gateway not answering, calling the API directly: %s", preview(exc), extra=extra)
                            reset_mode()                     # the local guard takes over for the rest of the turn
                            call.mode, call.endpoint, call.gateway_caller = "openai", "", ""
                        transient = any(s in str(exc) for s in ("timed out", "HTTP 5", "URLError", "Connection", "exit -"))
                        if transient and attempt <= C.LLM_RETRIES:
                            log.warning("llm call=%s transient failure, retrying: %s", call.call_id, preview(exc), extra=extra)
                            time.sleep(1.5 * attempt)
                            continue
                        raise
                if schema:
                    try:
                        call.parsed = json.loads(call.response_text)
                    except json.JSONDecodeError as exc:
                        raise LLMError(f"response is not valid JSON: {exc}: {preview(call.response_text, 200)}") from exc
                else:
                    call.parsed = call.response_text
                call.ok = True
                sp.set_outputs(call.parsed)
                sp.set_attributes({"mlflow.chat.tokenUsage": tracking.chat_usage(call.usage),
                                   "mlflow.llm.model": call.model, "kartify.attempts": call.attempts,
                                   "kartify.gateway_caller": call.gateway_caller or None})
                return call
            except LLMError as exc:
                call.error = str(exc)
                sp.set_attributes({"kartify.error": call.error[:500], "kartify.guardrail": call.guardrail})
                log.error("✗ llm %s/%s call=%s %s", node, purpose, call.call_id, preview(exc, 300), extra=extra)
                raise
            finally:
                call.duration_s = round(time.perf_counter() - t0, 2)
                if call.ok:
                    log.info("← llm %s/%s call=%s %.1fs in=%s out=%s → %s", node, purpose, call.call_id,
                             call.duration_s, call.usage.get("input_tokens"), call.usage.get("output_tokens"),
                             preview(call.response_text, 120), extra=extra)
                if sink is not None:
                    sink.append(call)

    # ── transports ───────────────────────────────────────────────────────────────────────────────────────────
    def _dispatch(self, call: LLMCall, messages: list[dict], schema: dict | None):
        if call.mode == "codex":
            try:
                out = codex_cli.run("\n\n".join(m["content"] for m in messages), schema)
            except codex_cli.CodexError as exc:
                raise LLMError(str(exc)) from exc
            call.response_text, call.usage, call.model = out["text"], out["usage"], out["model"]
            return
        if call.mode == "gateway":
            url = C.MLFLOW_TRACKING_URI.rstrip("/") + "/gateway/mlflow/v1/chat/completions"
            # traceparent: W3C context for distributed tracing. X-MLflow-Gateway-Caller: stored by the gateway as trace
            # metadata (mlflow.gateway.caller), so each gateway trace (with its guardrail spans) can be found from ours.
            call.gateway_caller = f"kartify:{tracking.current_trace_id() or 'no-trace'}:{call.call_id}"
            headers = {"Content-Type": "application/json", "X-MLflow-Gateway-Caller": call.gateway_caller,
                       **tracking.traceparent_headers()}
            model = call.endpoint
        elif call.mode == "openai":
            key = C.openai_key()
            if not key:
                raise LLMError("OPENAI_API_KEY is not set")
            url = C.OPENAI_BASE_URL.rstrip("/") + "/chat/completions"
            headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
            model = C.OPENAI_MODEL
        else:
            raise LLMError("No model access configured: start the local stack (scripts/dev.sh), install the Codex CLI, "
                           "or set OPENAI_API_KEY")
        body = {"model": model, "messages": messages}
        if schema:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": call.schema_name or "reply", "schema": schema, "strict": True}}
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=C.CODEX_TIMEOUT_S + 30) as r:
                call.http_status = r.status
                out = json.loads(r.read())
        except urllib.error.HTTPError as e:
            call.http_status = e.code
            text = e.read().decode(errors="replace")
            if "Guardrail" in text and "blocked" in text:
                name, _, why = text.partition("blocked:")
                guard = name.split("Guardrail")[-1].strip(" '\":")
                call.guardrail = guard
                raise GuardrailBlocked(guard, why.strip(" \"}")[:400]) from None
            if e.code == 429:
                raise LLMError(f"HTTP 429 budget or rate limit: {text[:300]}") from None
            raise LLMError(f"HTTP {e.code}: {text[:400]}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise LLMError(f"URLError {e}") from None
        msg = out["choices"][0]["message"]
        call.response_text = (msg.get("content") or "").strip()
        call.model = out.get("model") or model
        u = out.get("usage") or {}
        call.usage = {"input_tokens": int(u.get("prompt_tokens") or 0), "output_tokens": int(u.get("completion_tokens") or 0),
                      "cached_input_tokens": int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
                      "reasoning_output_tokens": int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)}
