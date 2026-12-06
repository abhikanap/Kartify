"""MLflow: one experiment for the agent, one RUN per chat session (or scenario suite), one TRACE per turn.

    experiment  kartify-support
      run       session-<id> · C1010 · O40327      params: mode, model, thresholds, prompt versions
                                                    metrics per turn (step = turn): latency, calls, tokens, quality
        trace   kartify_turn                        tags: outcome, intent, customer, order; session_id
          span  node: input_guard / router / specialists / responder / critique#n / revise#n / guard ...
            span  llm: <role> (LLM)                  prompt, schema, response, token usage
              span  gateway/<endpoint> (mirror)      the gateway's own trace id, via the traceparent header
            span  tool: fetch_order / refund_engine / create_return_request (TOOL)
            span  retriever: policy_search (RETRIEVER) the clauses returned, with scores
        assessments on the trace: groundedness, precision, completeness (LLM_JUDGE: critic),
                                  deterministic checks (CODE), customer thumbs up/down (HUMAN)

Everything is a no-op when MLFLOW_TRACKING_URI is empty (e.g. Render without an MLflow server).
"""
from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from typing import Any

from kartify import config as C
from kartify.logging_setup import get_logger

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
log = get_logger("kartify.tracking")
_STATE: dict = {}
_LOCK = threading.Lock()


def enabled() -> bool:
    return bool(C.MLFLOW_TRACKING_URI) and _init()


def _init() -> bool:
    with _LOCK:
        if "ok" in _STATE:
            return _STATE["ok"]
        try:
            import mlflow
            mlflow.set_tracking_uri(C.MLFLOW_TRACKING_URI)
            exp = mlflow.set_experiment(C.EXPERIMENT)
            _STATE.update(ok=True, experiment_id=exp.experiment_id)
            log.info("MLflow tracking on: %s experiment=%s (%s)", C.MLFLOW_TRACKING_URI, C.EXPERIMENT, exp.experiment_id)
        except Exception as exc:                     # a missing server must never break the chat
            log.warning("MLflow tracking disabled: %s", exc)
            _STATE.update(ok=False, experiment_id=None)
        return _STATE["ok"]


def experiment_id(name: str | None = None) -> str | None:
    if not enabled():
        return None
    if not name or name == C.EXPERIMENT:
        return _STATE["experiment_id"]
    from mlflow import MlflowClient
    client = MlflowClient()
    exp = client.get_experiment_by_name(name)
    return exp.experiment_id if exp else client.create_experiment(name)


def ui_url(path: str = "") -> str:
    base = os.getenv("KARTIFY_MLFLOW_PUBLIC_URL", C.MLFLOW_TRACKING_URI).rstrip("/")
    return f"{base}/{path.lstrip('/')}" if path else base


# ── Spans ─────────────────────────────────────────────────────────────────────────────────────────────────────
class _NullSpan:
    trace_id = None
    span_id = None

    def set_inputs(self, *_): pass
    def set_outputs(self, *_): pass
    def set_attribute(self, *_): pass
    def set_attributes(self, *_): pass
    def set_status(self, *_): pass


@contextmanager
def span(name: str, span_type: str = "CHAIN", inputs: Any = None, attributes: dict | None = None,
         run_id: str | None = None):
    """An MLflow span when tracking is on, otherwise a do-nothing stand-in. Exceptions mark the span as ERROR."""
    if not enabled():
        yield _NullSpan()
        return
    import mlflow
    kwargs = {"name": name, "span_type": span_type}
    if run_id:
        kwargs["run_id"] = run_id
    with mlflow.start_span(**kwargs) as s:
        if inputs is not None:
            s.set_inputs(inputs)
        if attributes:
            s.set_attributes({k: v for k, v in attributes.items() if v is not None})
        yield s


def update_trace(tags: dict | None = None, session_id: str | None = None, user: str | None = None,
                 request_preview: str | None = None, response_preview: str | None = None):
    if not enabled():
        return
    import mlflow
    try:
        mlflow.update_current_trace(tags={k: str(v) for k, v in (tags or {}).items()}, session_id=session_id,
                                    user=user, request_preview=request_preview, response_preview=response_preview)
    except Exception as exc:
        log.debug("update_current_trace failed: %s", exc)


def traceparent_headers() -> dict:
    """W3C traceparent for the active span, so the AI Gateway adds its own span to OUR trace (distributed tracing)."""
    if not enabled():
        return {}
    try:
        from mlflow.tracing import get_tracing_context_headers_for_http_request
        return get_tracing_context_headers_for_http_request() or {}
    except Exception:
        return {}


def current_trace_id() -> str | None:
    if not enabled():
        return None
    import mlflow
    sp = mlflow.get_current_active_span()
    return sp.trace_id if sp else None


def gateway_traces_for(app_trace_id: str, max_results: int = 50) -> list:
    """The AI Gateway's own traces (provider call + guardrail judges) for one app trace, via the caller header."""
    if not (enabled() and app_trace_id):
        return []
    from mlflow import MlflowClient
    client = MlflowClient()
    exp = client.get_experiment_by_name(C.GATEWAY_EXPERIMENT)
    if not exp:
        return []
    out = []
    for t in client.search_traces(locations=[exp.experiment_id], max_results=max_results):
        caller = (t.info.request_metadata or {}).get("mlflow.gateway.caller", "")
        if caller.startswith(f"kartify:{app_trace_id}:"):
            out.append(t)
    return out


def chat_usage(usage: dict) -> dict:
    """MLflow's token-usage attribute shape (summed into the trace's token usage in the UI)."""
    i, o = int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
    return {"input_tokens": i, "output_tokens": o, "total_tokens": i + o}


# ── Feedback (assessments) ────────────────────────────────────────────────────────────────────────────────────
def log_feedback(trace_id: str | None, name: str, value, source: str = "LLM_JUDGE", source_id: str = "critic",
                 rationale: str | None = None):
    if not (enabled() and trace_id):
        return
    import mlflow
    from mlflow.entities import AssessmentSource
    try:
        mlflow.log_feedback(trace_id=trace_id, name=name, value=value, rationale=rationale,
                            source=AssessmentSource(source_type=source, source_id=source_id))
    except Exception as exc:
        log.warning("log_feedback %s failed: %s", name, exc)


# ── Runs (sessions, scenario suites) ──────────────────────────────────────────────────────────────────────────
def start_run(name: str, params: dict, tags: dict | None = None, experiment: str | None = None) -> str | None:
    """Create a run WITHOUT making it the thread's active run (Streamlit reruns the script on several threads)."""
    if not enabled():
        return None
    from mlflow import MlflowClient
    client = MlflowClient()
    run = client.create_run(experiment_id(experiment), run_name=name, tags={k: str(v) for k, v in (tags or {}).items()})
    for k, v in params.items():
        client.log_param(run.info.run_id, k, str(v)[:6000])
    return run.info.run_id


def log_metrics(run_id: str | None, metrics: dict, step: int | None = None):
    if not (enabled() and run_id):
        return
    from mlflow import MlflowClient
    client = MlflowClient()
    for k, v in metrics.items():
        if isinstance(v, (int, float)) and v == v:
            client.log_metric(run_id, k, float(v), step=step or 0)


def set_run_tags(run_id: str | None, tags: dict):
    if not (enabled() and run_id):
        return
    from mlflow import MlflowClient
    client = MlflowClient()
    for k, v in tags.items():
        client.set_tag(run_id, k, str(v))


def log_dict(run_id: str | None, data, artifact_file: str):
    if not (enabled() and run_id):
        return
    from mlflow import MlflowClient
    MlflowClient().log_dict(run_id, data, artifact_file)


def log_table(run_id: str | None, rows: list[dict], artifact_file: str):
    if not (enabled() and run_id and rows):
        return
    import pandas as pd
    from mlflow import MlflowClient
    MlflowClient().log_table(run_id, pd.DataFrame(rows), artifact_file)


def end_run(run_id: str | None, status: str = "FINISHED"):
    if not (enabled() and run_id):
        return
    from mlflow import MlflowClient
    MlflowClient().set_terminated(run_id, status=status)


def flush():
    if enabled():
        import mlflow
        try:
            mlflow.flush_trace_async_logging()
        except Exception:
            pass
