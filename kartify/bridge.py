"""The Codex CLI as an OpenAI-compatible HTTP provider on 127.0.0.1, so the MLflow AI Gateway (and LangWatch
Scenario, through litellm) can use your ChatGPT subscription like any other provider.

    POST /v1/chat/completions   messages (+ response_format json_schema) (+ tools / tool_choice) -> one codex exec
    GET  /v1/models, /health

Tool calling is EMULATED: the CLI has no function-calling API, so when a request carries `tools`, the bridge asks Codex
for a strict JSON object {"tool_name": <one of the tools>, "arguments_json": "<JSON object>"} (or {"tool_name": "none",
"content": ...} when the tool is optional) and returns it as an OpenAI `tool_calls` message. That is what LangWatch
Scenario's JudgeAgent (`finish_test`, `tool_choice="required"`) needs.

Only requests carrying the bridge's random local token are served (the gateway stores it encrypted as its secret).

    python -m kartify.bridge --port 8777 --token-file runs/lab/.bridge_token
"""
from __future__ import annotations

import argparse
import hmac
import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from kartify import codex_cli


def _content(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, list):
        c = "\n".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""


def messages_to_prompt(messages: list[dict]) -> str:
    """Codex takes one prompt: the chat becomes labelled sections, in order (tool calls and results included)."""
    parts = []
    for m in messages:
        role = m.get("role", "user").upper()
        body = _content(m)
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", {})
            body += f"\n[called tool {fn.get('name')} with {fn.get('arguments')}]"
        if role == "TOOL":
            role = f"TOOL RESULT ({m.get('tool_call_id', '')})"
        parts.append(f"### {role}\n{body}")
    return "\n\n".join(parts)


def _tool_prompt_and_schema(tools: list[dict], tool_choice) -> tuple[str, dict, bool]:
    fns = [t["function"] for t in tools if t.get("type") == "function"]
    forced = None
    if isinstance(tool_choice, dict):
        forced = (tool_choice.get("function") or {}).get("name")
    required = tool_choice == "required" or forced is not None
    names = [forced] if forced else [f["name"] for f in fns]
    lines = ["\n\n### TOOLS",
             "You can call exactly one of these tools. Reply with JSON: {\"tool_name\": ..., \"arguments_json\": \"<a JSON "
             "object, as a string, matching the tool's parameters>\", \"content\": \"\"}."]
    if not required:
        lines.append("If no tool is needed, reply with tool_name \"none\", arguments_json \"{}\" and your answer in content.")
    for f in fns:
        if f["name"] in names:
            lines.append(f"- {f['name']}: {f.get('description', '')}\n  parameters (JSON schema): {json.dumps(f.get('parameters', {}))}")
    schema = {"type": "object", "additionalProperties": False, "required": ["tool_name", "arguments_json", "content"],
              "properties": {"tool_name": {"type": "string", "enum": names + ([] if required else ["none"])},
                             "arguments_json": {"type": "string"}, "content": {"type": "string"}}}
    return "\n".join(lines), schema, required


def chat_reply(body: dict) -> dict:
    prompt = messages_to_prompt(body.get("messages") or [])
    schema = None
    fmt = body.get("response_format") or {}
    if fmt.get("type") == "json_schema":
        schema = (fmt.get("json_schema") or {}).get("schema")
    elif fmt.get("type") == "json_object":
        prompt += "\n\nReply with a single JSON object."
    tools = [t for t in (body.get("tools") or []) if t.get("type") == "function"]
    use_tools = bool(tools) and body.get("tool_choice") != "none"
    if use_tools:
        extra, schema, _ = _tool_prompt_and_schema(tools, body.get("tool_choice", "auto"))
        prompt += extra
    out = codex_cli.run(prompt, schema=schema)
    u = out["usage"]
    message: dict = {"role": "assistant", "content": out["text"]}
    finish = "stop"
    if use_tools:
        choice = json.loads(out["text"])
        if choice["tool_name"] != "none":
            try:
                args = json.loads(choice["arguments_json"] or "{}")
            except json.JSONDecodeError:
                args = {}
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": f"call_{uuid.uuid4().hex[:20]}", "type": "function",
                "function": {"name": choice["tool_name"], "arguments": json.dumps(args)}}]}
            finish = "tool_calls"
        else:
            message = {"role": "assistant", "content": choice.get("content", "")}
    return {"id": f"chatcmpl-{uuid.uuid4().hex[:24]}", "object": "chat.completion", "created": int(time.time()),
            "model": out["model"], "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {"prompt_tokens": u["input_tokens"], "completion_tokens": u["output_tokens"],
                      "total_tokens": u["input_tokens"] + u["output_tokens"],
                      "prompt_tokens_details": {"cached_tokens": u["cached_input_tokens"]},
                      "completion_tokens_details": {"reasoning_tokens": u["reasoning_output_tokens"]}}}


class Handler(BaseHTTPRequestHandler):
    token = ""

    def log_message(self, fmt, *args):
        print(f"{time.strftime('%H:%M:%S')} {self.command} {self.path} {args[1] if len(args) > 1 else ''}", flush=True)

    def _send(self, status: int, payload: dict):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorised(self) -> bool:
        sent = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        return bool(self.token) and hmac.compare_digest(sent, self.token)

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"status": "ok"})
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            return self._send(200, {"object": "list", "data": [{"id": codex_cli._RESOLVED.get("model", "codex"), "object": "model"}]})
        self._send(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if not self._authorised():
            return self._send(401, {"error": {"message": "missing or wrong bridge token"}})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path.rstrip("/") in ("/v1/chat/completions", "/chat/completions"):
                return self._send(200, chat_reply(body))
            self._send(404, {"error": {"message": f"unknown path {self.path}"}})
        except Exception as e:
            self._send(500, {"error": {"message": f"{type(e).__name__}: {str(e)[:500]}"}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--token-file", required=True)
    a = ap.parse_args()
    Handler.token = Path(a.token_file).read_text(encoding="utf-8").strip()
    print(f"codex bridge on 127.0.0.1:{a.port} (model {codex_cli.resolve_model()})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
