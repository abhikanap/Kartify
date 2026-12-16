"""MLflow inside the app's own container, so a single Render web service has tracing and an MLflow UI with no setup.

    browser ── https://<app>/mlflow/ ──► read-only proxy (this module, in the Streamlit server)
    agent   ── http://127.0.0.1:5000 ──► MLflow server (one child process, SQLite, localhost only)

When it runs: KARTIFY_EMBED_MLFLOW=on (the Dockerfile sets it) and MLFLOW_TRACKING_URI is empty. An external server
always wins. Locally, scripts/run_all.sh starts the full stack instead, so this stays off.

Why a proxy: a Render URL is public and MLflow has no login. The proxy forwards only what the UI needs to READ; creating,
changing or deleting anything, the AI Gateway and MLflow's assistant are refused. The agent writes over localhost.

`mlflow server` keeps an idle parent process of ~200 MB next to the real one, too much for a 512 MB instance, so the
child runs MLflow's ASGI app directly. This module must not import kartify.config: app.py calls start() first, and
start() sets the variables config reads.
"""
from __future__ import annotations

import http.client
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HOST = "127.0.0.1"
ROUTE = "/mlflow"
_STATUS = {"state": "off", "detail": ""}               # off | starting | ready | failed
_PROC: subprocess.Popen | None = None
_LOCK = threading.Lock()
_PAGE_SHOWN = threading.Event()


def _port() -> int:
    return int(os.getenv("KARTIFY_EMBED_MLFLOW_PORT") or 5000)


def status() -> dict:
    return dict(_STATUS)


# ── the server (child process) ────────────────────────────────────────────────────────────────────────────────
def start() -> bool:
    """Called once by app.py, before anything reads kartify.config. Returns True when the embedded server is used."""
    with _LOCK:
        if _STATUS["state"] != "off":
            return True
        if os.getenv("KARTIFY_EMBED_MLFLOW", "off").lower() != "on" or os.getenv("MLFLOW_TRACKING_URI"):
            return False
        _STATUS.update(state="starting", detail="")
    os.environ["MLFLOW_TRACKING_URI"] = f"http://{HOST}:{_port()}"
    os.environ["KARTIFY_MLFLOW_PUBLIC_URL"] = ROUTE
    threading.Thread(target=_supervise, name="embedded-mlflow", daemon=True).start()
    return True


def page_shown() -> None:
    """kartify_ui.py calls this when a page is drawn: the server may use the CPU now."""
    _PAGE_SHOWN.set()


def _healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            return r.status == 200
    except OSError:
        return False


def _supervise(restarts: int = 3) -> None:
    global _PROC
    # Visitors first: a free instance has 0.1 CPU, and starting both at once made the first page take 134 s, not 35 s.
    _PAGE_SHOWN.wait(timeout=float(os.getenv("KARTIFY_EMBED_MLFLOW_DELAY") or 120))

    home = Path(os.getenv("KARTIFY_RUNS_DIR") or "runs").resolve() / "embedded-mlflow"
    home.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items()
           if k not in ("OPENAI_API_KEY", "LANGWATCH_API_KEY", "MLFLOW_TRACKING_URI")}     # it needs no credentials
    for attempt in range(restarts + 1):
        _STATUS.update(state="starting", detail="")
        with (home / "server.log").open("a") as out:
            _PROC = subprocess.Popen([sys.executable, "-m", "kartify.embedded_mlflow", str(home), str(_port())], env=env,
                                     stdout=out, stderr=subprocess.STDOUT, cwd=Path(__file__).resolve().parent.parent)
        while _PROC.poll() is None:
            if _STATUS["state"] == "starting" and _healthy(f"http://{HOST}:{_port()}/health"):
                _STATUS.update(state="ready")
            time.sleep(2)
        _STATUS.update(state="failed", detail=f"MLflow exited with code {_PROC.returncode}; see {home / 'server.log'}")
        print(f"[embedded-mlflow] {_STATUS['detail']} (attempt {attempt + 1})", file=sys.stderr, flush=True)
        time.sleep(5 * (attempt + 1))


def _serve(home: str, port: int) -> None:
    """Runs in the child: what `mlflow server --workers 1` does, without its parent process."""
    os.environ.update({"MLFLOW_SERVER_ENABLE_JOB_EXECUTION": "false", "MLFLOW_DISABLE_AGENT_HINT": "1"})
    # MLflow prices tokens with litellm when it is installed, which costs 270 MB on the first trace. Hiding it here makes
    # MLflow use its own price table; the scenario simulator (another process) still has litellm.
    sys.modules["litellm"] = None
    import mlflow.server as server
    import uvicorn
    os.environ.update({server.BACKEND_STORE_URI_ENV_VAR: f"sqlite:///{home}/mlflow.db",
                       server.ARTIFACT_ROOT_ENV_VAR: "mlflow-artifacts:/",
                       server.ARTIFACTS_DESTINATION_ENV_VAR: f"{home}/artifacts",
                       server.SERVE_ARTIFACTS_ENV_VAR: "true",
                       server._MLFLOW_SGI_NAME.name: "uvicorn"})
    uvicorn.run("mlflow.server.fastapi_app:app", host=HOST, port=port, log_level="warning")


# ── the read-only proxy (in the Streamlit server) ─────────────────────────────────────────────────────────────
_READ_PATH = re.compile(r"(|version|health|get-artifact|graphql|model-versions/get-artifact|static-files/.+|"
                        r"ajax-api/[23]\.\d/mlflow(-artifacts)?/.+)")
_NEVER = re.compile(r"(^|/)(gateway|gateway-proxy|assistant|scorers/online|jobs?|secrets|users|webhooks)(/|-|$)")
_SEARCH_POST = re.compile(r"graphql|ajax-api/[23]\.\d/mlflow/.*(search|metrics|batchGet|batch-get|get-history-bulk)[\w-]*")
_PASS_REQUEST = ("accept", "accept-encoding", "content-type", "if-none-match", "if-modified-since", "range")
_PASS_RESPONSE = ("content-type", "content-encoding", "content-length", "content-disposition", "content-range", "cache-control",
                  "etag", "last-modified", "vary")
_MAX_BODY = 256 * 1024


def allowed(method: str, path: str) -> bool:
    """True only for requests that read data. Everything else (writes, gateway, assistant) is refused."""
    if ".." in path or not _READ_PATH.fullmatch(path) or (_NEVER.search(path) and not path.startswith("static-files/")):
        return False
    return method in ("GET", "HEAD") or (method == "POST" and bool(_SEARCH_POST.fullmatch(path)))


async def proxy(request):
    from starlette.concurrency import run_in_threadpool
    from starlette.responses import HTMLResponse, PlainTextResponse, RedirectResponse, StreamingResponse

    if request.url.path == ROUTE:                              # the UI uses relative URLs: it needs the trailing slash
        return RedirectResponse(ROUTE + "/")
    path = request.path_params.get("path", "")
    if not allowed(request.method, path):
        return PlainTextResponse("This public MLflow view is read-only.", status_code=403)
    if _STATUS["state"] == "off":                              # an external server, or tracing is not set up
        return PlainTextResponse("No MLflow runs inside this app. See the MLflow link in the sidebar.", status_code=404)
    if _STATUS["state"] != "ready":
        page = ('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="5"><title>MLflow</title>'
                '<body style="font:16px/1.6 system-ui;max-width:640px;margin:80px auto;padding:0 20px"><h1>MLflow is {}</h1>'
                '<p>{}</p><p><a href="/">Back to the app</a></p>')
        failed = _STATUS["state"] == "failed"
        return HTMLResponse(page.format("restarting" if failed else "starting", "This page reloads by itself. On a free "
                                        "instance the first start can take a minute or two."),
                            status_code=503, headers={"Retry-After": "5"})
    body = b""
    async for chunk in request.stream():
        body += chunk
        if len(body) > _MAX_BODY:
            return PlainTextResponse("Request too large", status_code=413)
    target = "/" + path + (f"?{request.url.query}" if request.url.query else "")
    headers = {k: v for k, v in request.headers.items() if k in _PASS_REQUEST}

    def send():
        conn = http.client.HTTPConnection(HOST, _port(), timeout=60)
        conn.request(request.method, target, body=body or None, headers=headers)
        return conn, conn.getresponse()

    try:
        conn, upstream = await run_in_threadpool(send)
    except OSError:
        return PlainTextResponse("MLflow is not answering; try again in a moment.", status_code=502)

    def chunks():
        try:
            while data := upstream.read(64 * 1024):
                yield data
        finally:
            conn.close()

    return StreamingResponse(chunks(), status_code=upstream.status,
                             headers={k: v for k, v in upstream.getheaders() if k.lower() in _PASS_RESPONSE})


if __name__ == "__main__":
    _serve(sys.argv[1], int(sys.argv[2]))
