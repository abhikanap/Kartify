"""OPENAI_API_KEY and OPENAI_API_BASE: the app must call that address with that key, however they were pasted in."""
from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

os.environ["MLFLOW_TRACKING_URI"] = ""
os.environ.setdefault("KARTIFY_OPS_DB", "/tmp/kartify-test-ops.db")
os.environ.setdefault("KARTIFY_RUNS_DIR", "/tmp/kartify-test-runs")

import pytest  # noqa: E402

from kartify import config as C, llm as L  # noqa: E402

KEY = "sk-test-123"


@pytest.fixture
def api(monkeypatch):
    """A small OpenAI-compatible server that only accepts KEY."""
    class H(BaseHTTPRequestHandler):
        def _send(self, ok_body):
            ok = self.headers.get("Authorization") == f"Bearer {KEY}"
            body = json.dumps(ok_body if ok else {"error": {"message": "Incorrect API key"}}).encode()
            self.send_response((200 if self.path.startswith("/v1/") else 404) if ok else 401)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send({"data": []})

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self._send({"model": "m", "choices": [{"message": {"content": "hello"}}], "usage": {}})

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_BASE", f" http://127.0.0.1:{server.server_port}/v1/\n")
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    monkeypatch.setattr(C, "OPENAI_BASE_URL", C.openai_base())
    monkeypatch.setattr(C, "LLM_MODE", "openai")
    L.reset_mode()
    yield server
    server.shutdown()
    L.reset_mode()


@pytest.mark.parametrize("key", [KEY, KEY + "\n", f"  {KEY} ", f'"{KEY}"'])
def test_chat_and_check_use_the_key_and_base(api, monkeypatch, key):
    monkeypatch.setenv("OPENAI_API_KEY", key)
    assert L.check_openai() == "ok"
    assert L.LLM().call("router", "n", "p", "hi").response_text == "hello"


def test_wrong_and_missing_key(api, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-wrong")
    assert L.check_openai() == "rejected"
    with pytest.raises(L.LLMError, match="HTTP 401"):
        L.LLM().call("router", "n", "p", "hi")
    monkeypatch.setenv("OPENAI_API_KEY", " ")
    assert L.check_openai() == "no_key"
    with pytest.raises(L.LLMError, match="not set"):
        L.LLM().call("router", "n", "p", "hi")


def test_unreachable(api, monkeypatch):
    monkeypatch.setattr(C, "OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    assert L.check_openai() == "unreachable"


@pytest.mark.parametrize("base,sdk,expected", [
    ("", "", "https://api.openai.com/v1"), ("https://a/v1/", "", "https://a/v1"), ("", "https://b/v1", "https://b/v1"),
    ("https://a/v1", "https://b/v1", "https://a/v1"), ("https://api.openai.com/", "", "https://api.openai.com/v1"),
])
def test_base_url_names(monkeypatch, base, sdk, expected):
    monkeypatch.setenv("OPENAI_API_BASE", base)
    monkeypatch.setenv("OPENAI_BASE_URL", sdk)
    assert C.openai_base() == expected
