"""Offline tests for the MLflow features around the agent: gateway switching, live prompts, the MCP server, skills, evaluation."""
from __future__ import annotations

import os
import types

os.environ["MLFLOW_TRACKING_URI"] = ""
os.environ.setdefault("KARTIFY_OPS_DB", "/tmp/kartify-test-ops.db")
os.environ.setdefault("KARTIFY_RUNS_DIR", "/tmp/kartify-test-runs")

import pytest  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from starlette.routing import Route  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from kartify import config as C, embedded_mlflow as E, evaluate, llm as L, mcp_server as M, prompts as P, registry, tracking  # noqa: E402


# ── the public /mlflow/ route and the gateway ─────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("path", ["endpoints/list", "guardrails/list", "budgets/list", "secrets/config"])
def test_gateway_settings_can_be_read_but_not_changed(path):
    assert E.allowed("GET", f"ajax-api/3.0/mlflow/gateway/{path}")
    assert not E.allowed("POST", f"ajax-api/3.0/mlflow/gateway/{path}")


@pytest.mark.parametrize("path", ["secrets/list", "secrets/get", "endpoints/../secrets/list", "endpoints/list/../../secrets/list", "endpoints/get-config"])
def test_stored_key_is_never_reachable(path):
    assert not E.allowed("GET", f"ajax-api/3.0/mlflow/gateway/{path}")


@pytest.mark.parametrize("path", ["gateway/mlflow/v1/chat/completions", "gateway/openai/v1/chat/completions"])
def test_visitors_cannot_call_a_model(path):
    assert not E.allowed("POST", path) and not E.allowed("GET", path)


# ── switching between the gateway and the direct route ────────────────────────────────────────────────────────
def test_half_configured_gateway_is_not_used(monkeypatch):
    monkeypatch.setattr(C, "MLFLOW_TRACKING_URI", "http://127.0.0.1:9")
    monkeypatch.setitem(E._STATUS, "state", "ready")
    monkeypatch.setitem(E._GATEWAY, "state", "starting")
    monkeypatch.setattr(L.urllib.request, "urlopen", lambda *a, **k: pytest.fail("must not ask the gateway yet"))
    assert not L._gateway_ready()


def test_lost_gateway_falls_back_to_the_api(monkeypatch):
    used = []

    def dispatch(self, call, messages, schema):
        used.append(call.mode)
        if call.mode == "gateway":
            raise L.LLMError("URLError connection refused")
        call.response_text = "hello"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setitem(E._STATUS, "state", "ready")
    monkeypatch.setattr(L.LLM, "_dispatch", dispatch)
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    monkeypatch.setattr(L, "mode", lambda: "gateway")
    assert L.LLM().call("router", "n", "p", "hi").response_text == "hello"
    assert used == ["gateway", "openai"]


# ── prompts ───────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("change,uses_registry", [(lambda t: t + "\nBe brief.", True), (lambda t: "No variables at all", False)])
def test_registry_prompt_is_used_only_when_its_variables_match(monkeypatch, change, uses_registry):
    import mlflow
    code = P.REGISTRY["kartify-responder"]
    monkeypatch.setattr(tracking, "enabled", lambda: True)
    monkeypatch.setattr(mlflow.genai, "load_prompt", lambda *a, **k: types.SimpleNamespace(template=P._to_registry(change(code))))
    assert P.get("kartify-responder") == (change(code) if uses_registry else code)


def test_prompts_survive_the_registry_format():
    for name, text in P.REGISTRY.items():
        assert P._to_registry(text).replace("{{", "{").replace("}}", "}") == text, name
        assert P.get(name) == text                                        # MLflow off: the code's prompt


# ── MCP ───────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def mcp():
    client = TestClient(Starlette(routes=[Route("/mcp", M.endpoint, methods=["GET", "POST", "DELETE"])]), base_url="http://app")

    def call(method, **params):
        return client.post("/mcp", json={"jsonrpc": "2.0", "id": 7, "method": method, "params": params}).json()
    call.client = client
    return call


def test_mcp_handshake_and_tools(mcp):
    r = mcp("initialize", protocolVersion="2025-06-18")
    assert r["id"] == 7 and r["result"]["protocolVersion"] == "2025-06-18" and "tools" in r["result"]["capabilities"]
    tools = mcp("tools/list")["result"]["tools"]
    assert [t["name"] for t in tools] == ["get_order_facts", "check_eligibility", "search_policy"]
    assert all(t["annotations"]["readOnlyHint"] for t in tools)


def test_mcp_tools_answer_like_the_agent(mcp):
    r = mcp("tools/call", name="check_eligibility", arguments={"customer_id": "C1010", "order_id": "O40327", "request": "replacement", "reason": "defective"})
    assert r["result"]["structuredContent"]["decision"]["outcome"] == "replacement_eligible"
    assert mcp("tools/call", name="search_policy", arguments={"query": "opened box fee"})["result"]["structuredContent"]["clauses"]


@pytest.mark.parametrize("name,args", [
    ("get_order_facts", {"customer_id": "C1014", "order_id": "O40327"}),          # someone else's order
    ("get_order_facts", {"customer_id": "C1010"}), ("get_order_facts", {"customer_id": "C1010", "order_id": 1}),
    ("search_policy", {"query": "x" * 501}), ("search_policy", {"query": "x", "k": 99}), ("drop_tables", {}),
    ("check_eligibility", {"customer_id": "C1010", "order_id": "O40327", "request": "everything"}),
])
def test_mcp_refuses_bad_calls(mcp, name, args):
    assert mcp("tools/call", name=name, arguments=args)["result"]["isError"]


def test_mcp_transport_rules(mcp):
    c = mcp.client
    assert c.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"}).status_code == 202
    assert c.get("/mcp").status_code == 405
    assert c.post("/mcp", content="{").status_code == 400
    assert c.post("/mcp", content="x" * (M.MAX_BODY + 1)).status_code == 413
    assert c.post("/mcp", json={}, headers={"Origin": "https://evil.example"}).status_code == 403
    assert mcp("no/such")["error"]["code"] == -32601


# ── skills and evaluation ─────────────────────────────────────────────────────────────────────────────────────
def test_skills_are_valid():
    folders = [p.parent for p in registry.SKILLS_DIR.glob("*/SKILL.md")]
    assert len(folders) == 2
    for f in folders:
        head = (f / "SKILL.md").read_text().split("---")[1]
        assert f"name: {f.name}" in head and "description: " in head


def test_golden_cases_point_at_real_orders():
    from kartify import store
    rows = evaluate.cases()
    assert len(rows) >= 10
    for r in rows:
        assert store.fetch_order(r["inputs"]["order_id"], r["inputs"]["customer_id"]) and r["expectations"]["criteria"]
