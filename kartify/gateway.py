"""The MLflow AI Gateway for Kartify, configured through its REST API (idempotent: safe to re-run).

    secret             how the gateway reaches the provider (stored encrypted; the app never sees it)
                       local: the Codex bridge (random local token) · Render: your OpenAI key
    model definition   provider + model + secret
    endpoints          one NAME per role: kartify-router, -responder, -critic, -judge, -simulator
                       usage tracking on -> one gateway trace per call (experiment kartify-gateway)
    guardrails         MLflow judges the gateway runs itself, in the server, on every call to an endpoint:
                         kartify-input-safety   BEFORE  VALIDATION on kartify-router     (prompt injection, data fishing)
                         kartify-output-safety  AFTER   VALIDATION on kartify-responder  (bank/OTP requests, abuse, leaks)
                       the judges call kartify-judge, which has no guardrails (so a guardrail never guards itself)
    budget             USD per day on the responder; REJECT answers HTTP 429 when it is used up

Applications call the gateway with an endpoint NAME in OpenAI format:
    POST {server}/gateway/mlflow/v1/chat/completions   {"model": "kartify-router", "messages": [...]}
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid

from kartify import config as C, prompts as P

API = "/api/3.0/mlflow"


class Gateway:
    def __init__(self, uri: str):
        self.uri = uri.rstrip("/")

    def _req(self, method: str, path: str, body: dict | None = None, timeout: int = 300):
        req = urllib.request.Request(self.uri + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"}, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                text = r.read().decode()
                return r.status, (json.loads(text) if text.strip() else {})
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="replace")
            try:
                return e.code, json.loads(text)
            except ValueError:
                return e.code, text[:500]

    def post(self, path: str, body: dict) -> dict:
        status, out = self._req("POST", API + path, body)
        if status != 200:
            raise RuntimeError(f"POST {path} -> HTTP {status}: {str(out)[:400]}")
        return out

    def delete(self, path: str, body: dict) -> dict:
        status, out = self._req("DELETE", API + path, body)
        if status != 200:
            raise RuntimeError(f"DELETE {path} -> HTTP {status}: {str(out)[:400]}")
        return out

    def get(self, path: str) -> dict:
        status, out = self._req("GET", API + path)
        if status != 200:
            raise RuntimeError(f"GET {path} -> HTTP {status}: {str(out)[:400]}")
        return out

    # ── objects (create or reuse by name) ────────────────────────────────────────────────────────────────────
    def secret(self, name: str, api_key: str, api_base: str | None, provider: str = "openai") -> str:
        auth = {"api_base": api_base} if api_base else {}
        for s in self.get("/gateway/secrets/list").get("secrets", []):
            if s.get("secret_name") == name:
                self.post("/gateway/secrets/update", {"secret_id": s["secret_id"], "secret_value": {"api_key": api_key},
                                                      "auth_config": auth})
                return s["secret_id"]
        return self.post("/gateway/secrets/create", {"secret_name": name, "secret_value": {"api_key": api_key},
                                                     "provider": provider, "auth_config": auth})["secret"]["secret_id"]

    def model(self, name: str, secret_id: str, model_name: str, provider: str = "openai") -> str:
        for m in self.get("/gateway/model-definitions/list").get("model_definitions", []):
            if m.get("name") == name:
                return m["model_definition_id"]
        return self.post("/gateway/model-definitions/create", {"name": name, "secret_id": secret_id, "provider": provider,
                                                               "model_name": model_name})["model_definition"]["model_definition_id"]

    def endpoints(self) -> list[dict]:
        return self.get("/gateway/endpoints/list").get("endpoints", [])

    def endpoint(self, name: str, model_id: str, experiment_id: str | None) -> dict:
        for e in self.endpoints():
            if e.get("name") == name:
                if [m.get("model_definition_id") for m in e.get("model_mappings", [])] != [model_id]:
                    # the provider changed (Codex <-> API key): point the existing endpoint at the new model
                    self.post("/gateway/endpoints/update", {"endpoint_id": e["endpoint_id"], "model_configs": [
                        {"model_definition_id": model_id, "linkage_type": "PRIMARY", "weight": 1.0}]})
                return e
        body = {"name": name, "usage_tracking": True,
                "model_configs": [{"model_definition_id": model_id, "linkage_type": "PRIMARY", "weight": 1.0}]}
        if experiment_id:
            body["experiment_id"] = experiment_id
        return self.post("/gateway/endpoints/create", body)["endpoint"]

    def budget(self, endpoint_id: str, usd: float, days: int = 1) -> dict:
        for b in self.get("/gateway/budgets/list").get("budget_policies", []):
            if b.get("target_value") == endpoint_id:
                return b
        return self.post("/gateway/budgets/create", {"budget_unit": "USD", "budget_amount": usd,
                                                     "duration": {"unit": "DAYS", "value": days}, "target_scope": "ENDPOINT",
                                                     "budget_action": "REJECT", "target_value": endpoint_id})

    def guardrails(self) -> list[dict]:
        return self.get("/gateway/guardrails/list").get("guardrails", [])

    def guardrail(self, name: str, scorer_id: str, version: int, stage: str) -> dict:
        """Create or reuse; a new judge version replaces the guardrail (detached from its endpoints first)."""
        for g in self.guardrails():
            if g.get("name") == name:
                if int((g.get("scorer") or {}).get("scorer_version", version)) == int(version):
                    return g
                for e in self.endpoints():
                    if any(c.get("guardrail_id") == g["guardrail_id"] for c in self.endpoint_guardrails(e["endpoint_id"])):
                        self.delete("/gateway/guardrails/remove-from-endpoint", {"endpoint_id": e["endpoint_id"],
                                                                                 "guardrail_id": g["guardrail_id"]})
                self.delete("/gateway/guardrails/delete", {"guardrail_id": g["guardrail_id"]})
        return self.post("/gateway/guardrails/create", {"name": name, "scorer_id": scorer_id, "scorer_version": version,
                                                        "stage": stage, "action": "VALIDATION"})["guardrail"]

    def attach(self, endpoint_id: str, guardrail_id: str, order: int = 1):
        status, out = self._req("GET", API + f"/gateway/guardrails/list-for-endpoint?endpoint_id={endpoint_id}")
        if status == 200 and any(c.get("guardrail_id") == guardrail_id for c in out.get("configs", out.get("guardrail_configs", []))):
            return
        self.post("/gateway/guardrails/add-to-endpoint", {"endpoint_id": endpoint_id, "guardrail_id": guardrail_id,
                                                          "execution_order": order})

    def endpoint_guardrails(self, endpoint_id: str) -> list[dict]:
        status, out = self._req("GET", API + f"/gateway/guardrails/list-for-endpoint?endpoint_id={endpoint_id}")
        return out.get("configs", out.get("guardrail_configs", [])) if status == 200 else []

    def objects(self) -> list[dict]:
        """A table of everything configured (secret values are never returned by the server)."""
        defs = {m["model_definition_id"]: m for m in self.get("/gateway/model-definitions/list").get("model_definitions", [])}
        rows = [{"object": "secret", "name": s.get("secret_name"), "detail": f"provider={s.get('provider')} · value encrypted"}
                for s in self.get("/gateway/secrets/list").get("secrets", [])]
        rows += [{"object": "model", "name": m.get("name"), "detail": f"{m.get('provider')} / {m.get('model_name')}"}
                 for m in defs.values()]
        gnames = {g["guardrail_id"]: g for g in self.guardrails()}
        for e in self.endpoints():
            served = [defs.get(c.get("model_definition_id"), {}).get("name", "?") for c in e.get("model_mappings", [])]
            gs = [f"{gnames.get(c['guardrail_id'], {}).get('name', '?')} ({gnames.get(c['guardrail_id'], {}).get('stage', '')})"
                  for c in self.endpoint_guardrails(e["endpoint_id"])]
            rows.append({"object": "endpoint", "name": e.get("name"),
                         "detail": f"serves {', '.join(served)}" + (f" · guardrails: {', '.join(gs)}" if gs else "")})
        rows += [{"object": "guardrail", "name": g.get("name"), "detail": f"{g.get('stage')} · {g.get('action')}"}
                 for g in gnames.values()]
        rows += [{"object": "budget", "name": b.get("budget_policy_id", "")[:12],
                  "detail": f"${b.get('budget_amount')} per {b.get('duration', {}).get('value')} "
                            f"{b.get('duration', {}).get('unit', '').lower()} → {b.get('budget_action')}"}
                 for b in self.get("/gateway/budgets/list").get("budget_policies", [])]
        return rows


def try_endpoint(endpoint: str, system: str, user: str) -> dict:
    """One raw call, for the MLflow lab page: exactly what was sent, what came back and who blocked it. No key is sent."""
    caller = f"kartify-lab:{uuid.uuid4().hex[:12]}"
    url = C.MLFLOW_TRACKING_URI.rstrip("/") + "/gateway/mlflow/v1/chat/completions"
    headers = {"Content-Type": "application/json", "X-MLflow-Gateway-Caller": caller}
    body = {"model": endpoint, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "max_tokens": 300}
    out = {"caller": caller, "request": {"POST": url, "headers": headers, "body": body}, "blocked_by": "", "reply": "", "error": ""}
    t0 = time.time()
    try:
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=120) as r:
            data = json.loads(r.read())
        out.update(status=200, reply=data["choices"][0]["message"].get("content") or "", usage=data.get("usage") or {})
    except urllib.error.HTTPError as e:
        text = e.read().decode(errors="replace")
        try:
            text = str(json.loads(text).get("detail", text))
        except ValueError:
            pass
        out["status"] = e.code
        if "Guardrail" in text and "blocked" in text:
            name, _, why = text.partition("blocked:")
            out.update(blocked_by=name.split("Guardrail")[-1].strip(" '\":"), reply=why.strip(" \"}")[:500])
        else:
            out["error"] = text[:400]
    except OSError as e:
        out.update(status=0, error=f"gateway not answering: {e}")
    out["seconds"] = round(time.time() - t0, 1)
    return out


def _register_judge(name: str, instructions: str, experiment_id: str) -> tuple[str, int]:
    """An MLflow judge (make_judge) the gateway can run as a guardrail. Returns (scorer_id, version)."""
    import mlflow
    from mlflow.genai.judges import make_judge
    from mlflow.tracking._tracking_service.utils import _get_store
    store = _get_store()
    existing = sorted([s for s in store.list_scorers(experiment_id) if s.scorer_name == name],
                      key=lambda s: -int(s.scorer_version))
    if existing and ((existing[0].serialized_scorer.instructions_judge_pydantic_data or {}).get("instructions")
                     == instructions):
        return existing[0].scorer_id, existing[0].scorer_version
    judge = make_judge(name=name, instructions=instructions, model=f"gateway:/{C.ENDPOINTS['judge']}",
                       feedback_value_type=bool)
    judge.register(experiment_id=experiment_id)
    s = max((s for s in store.list_scorers(experiment_id) if s.scorer_name == name), key=lambda s: int(s.scorer_version))
    return s.scorer_id, s.scorer_version


def setup(uri: str, provider: str = "codex", with_guardrails: bool = True, budget_usd: float = 20.0,
          quiet: bool = False) -> list[dict]:
    """Create or reuse every gateway object. provider: codex (local bridge) | openai (Render / API key)."""
    import mlflow
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri(uri)
    gw = Gateway(uri)
    # by id, without touching the active experiment: in the app, chats may be traced while this runs
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(C.GATEWAY_EXPERIMENT)
    gexp = exp.experiment_id if exp else client.create_experiment(C.GATEWAY_EXPERIMENT)
    if provider == "codex":
        from kartify import codex_cli
        from kartify.services import bridge_token
        sid = gw.secret("kartify-codex-bridge", bridge_token(), f"http://127.0.0.1:{C.BRIDGE_PORT}/v1")
        model_name = codex_cli.resolve_model()
        if model_name == "codex-default":
            model_name = "gpt-5"
        mid = gw.model("codex-subscription", sid, model_name)
    else:
        key = C.openai_key()
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        sid = gw.secret("kartify-openai", key, C.OPENAI_BASE_URL)
        mid = gw.model("openai-" + C.OPENAI_MODEL, sid, C.OPENAI_MODEL)
    eps = {role: gw.endpoint(name, mid, gexp) for role, name in C.ENDPOINTS.items()}
    gw.budget(eps["responder"]["endpoint_id"], budget_usd)
    if with_guardrails:
        inp_id, inp_v = _register_judge("kartify_input_safety", _judge_text(P.GUARDRAIL_INPUT), gexp)
        out_id, out_v = _register_judge("kartify_output_safety", _judge_text(P.GUARDRAIL_OUTPUT), gexp)
        g_in = gw.guardrail("kartify-input-safety", inp_id, inp_v, "BEFORE")
        g_out = gw.guardrail("kartify-output-safety", out_id, out_v, "AFTER")
        gw.attach(eps["router"]["endpoint_id"], g_in["guardrail_id"])
        gw.attach(eps["responder"]["endpoint_id"], g_out["guardrail_id"])
    try:
        versions = P.register_all()
        if not quiet:
            print("prompts registered:", versions)
    except Exception as exc:
        print("prompt registry skipped:", exc)
    from kartify import registry
    published = registry.publish_all()
    if not quiet:
        print("MCP server and skills:", published)
    rows = gw.objects()
    for r in [] if quiet else rows:
        print(f"  {r['object']:<10} {r['name']:<28} {r['detail']}")
    return rows


def _judge_text(text: str) -> str:
    """Guardrail judges return a boolean: true = allow, false = block."""
    return (text.replace('Answer "no" (block)', "Return false (block)").replace('answer "yes"', "return true")
            .replace('Otherwise answer "yes".', "Otherwise return true."))


if __name__ == "__main__":
    import sys
    setup(sys.argv[1] if len(sys.argv) > 1 else f"http://127.0.0.1:{C.MLFLOW_PORT}",
          provider=os.getenv("KARTIFY_GATEWAY_PROVIDER", "codex"))
