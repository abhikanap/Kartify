"""Offline tests for the in-container MLflow: what its public route lets through, and tracking that survives a lost server."""
from __future__ import annotations

import os

os.environ["MLFLOW_TRACKING_URI"] = ""
os.environ.setdefault("KARTIFY_OPS_DB", "/tmp/kartify-test-ops.db")
os.environ.setdefault("KARTIFY_RUNS_DIR", "/tmp/kartify-test-runs")

import pytest  # noqa: E402

from kartify import config as C, embedded_mlflow as E, tracking  # noqa: E402
from scenarios import results  # noqa: E402


@pytest.mark.parametrize("method,path", [
    ("GET", ""), ("GET", "static-files/static/js/main.js"), ("GET", "static-files/static/media/assistant-debug.svg"),
    ("GET", "ajax-api/2.0/mlflow/experiments/get"), ("GET", "get-artifact"), ("POST", "graphql"),
    ("POST", "ajax-api/3.0/mlflow/traces/search"), ("POST", "ajax-api/2.0/mlflow/runs/search"),
])
def test_reading_is_allowed(method, path):
    assert E.allowed(method, path)


@pytest.mark.parametrize("method,path", [
    ("POST", "ajax-api/2.0/mlflow/experiments/create"), ("POST", "ajax-api/2.0/mlflow/experiments/delete"),
    ("POST", "ajax-api/2.0/mlflow/runs/log-metric"), ("DELETE", "ajax-api/3.0/mlflow/traces/tr-1"),
    ("PATCH", "ajax-api/3.0/mlflow/traces/tr-1/tags"), ("POST", "ajax-api/3.0/mlflow/traces/delete-traces"),
    ("PUT", "ajax-api/2.0/mlflow-artifacts/artifacts/x"), ("POST", "ajax-api/3.0/mlflow/gateway/secrets/create"),
    ("GET", "ajax-api/3.0/mlflow/gateway/secrets/list"), ("GET", "ajax-api/2.0/mlflow/gateway-proxy"),
    ("POST", "gateway/mlflow/v1/chat/completions"), ("GET", "ajax-api/3.0/mlflow/assistant/config"),
    ("GET", "api/2.0/mlflow/experiments/search"), ("GET", "static-files/../../etc/passwd"), ("GET", "v1/traces"),
])
def test_everything_else_is_refused(method, path):
    assert not E.allowed(method, path)


def test_embedding_is_opt_in_and_an_external_server_wins(monkeypatch):
    monkeypatch.delenv("KARTIFY_EMBED_MLFLOW", raising=False)
    assert E.start() is False
    monkeypatch.setenv("KARTIFY_EMBED_MLFLOW", "on")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.example")
    assert E.start() is False and E.status()["state"] == "off"


def test_tracking_retries_a_server_that_was_not_ready(monkeypatch):
    """A sleeping or starting MLflow used to switch tracing off until the app restarted."""
    answers = iter(["not reachable yet", ""])
    monkeypatch.setattr(C, "MLFLOW_TRACKING_URI", "http://127.0.0.1:9")
    monkeypatch.setattr(tracking, "_STATE", {})
    monkeypatch.setattr(tracking, "_reachable", lambda uri: next(answers))
    monkeypatch.setattr("mlflow.set_tracking_uri", lambda uri: None)
    monkeypatch.setattr("mlflow.set_experiment", lambda name: type("X", (), {"experiment_id": "7"}))
    assert tracking.enabled() is False
    assert tracking.enabled() is False                      # inside the retry pause: no second request
    tracking._STATE["retry_at"] = 0
    assert tracking.enabled() is True and tracking.experiment_id() == "7"


def test_a_lost_server_never_breaks_the_chat(monkeypatch):
    monkeypatch.setattr(C, "MLFLOW_TRACKING_URI", "http://127.0.0.1:9")          # nothing listens there
    monkeypatch.setattr(tracking, "_STATE", {"ok": True, "experiment_id": "1"})

    def gone(*a, **k):
        raise ConnectionError("refused")
    monkeypatch.setattr("mlflow.start_span", gone)
    with tracking.span("turn") as sp:
        sp.set_outputs("still works")
    assert tracking.status()["state"] == "connecting"


def test_span_passes_the_callers_own_error_through():
    with pytest.raises(ValueError, match="mine"), tracking.span("x"):
        raise ValueError("mine")


def test_scenario_runs_are_off_on_render_unless_asked_for(monkeypatch):
    monkeypatch.delenv("KARTIFY_SIMULATOR_RUNS", raising=False)
    monkeypatch.delenv("RENDER", raising=False)
    assert results.runs_enabled()
    monkeypatch.setenv("RENDER", "true")
    assert not results.runs_enabled()
    monkeypatch.setenv("KARTIFY_SIMULATOR_RUNS", "on")
    assert results.runs_enabled()
