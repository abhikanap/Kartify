"""MLflow inside the app's own container, so a single Render web service has tracing and an MLflow UI with no setup.

    browser ── https://<app>/mlflow/ ──► read-only proxy (this module, in the Streamlit server)
    agent   ── http://127.0.0.1:5000 ──► MLflow server (one child process, SQLite, localhost only)

When it runs: KARTIFY_EMBED_MLFLOW=on (the Dockerfile sets it) and MLFLOW_TRACKING_URI is empty. An external server
always wins. Locally, scripts/run_all.sh starts the full stack instead, so this stays off.

The AI Gateway runs in it too (KARTIFY_EMBED_GATEWAY=on, the default, when there is an OPENAI_API_KEY): once the server is
up, this module stores the key in it (encrypted), creates the endpoints, guardrails and budget, and the agent's calls then
go through http://127.0.0.1:5000/gateway. Until then, and whenever MLflow is down, the agent calls the API directly.

Why a proxy: a Render URL is public and MLflow has no login. The proxy forwards only what the UI needs to READ; creating,
changing or deleting anything, calling a model through the AI Gateway, its stored key and MLflow's assistant are refused. The agent writes over localhost.

`mlflow server` keeps an idle parent process of ~200 MB next to the real one, too much for a 512 MB instance, so the
child runs MLflow's ASGI app directly. This module must not import kartify.config: app.py calls start() first, and
start() sets the variables config reads.
"""
from __future__ import annotations

import http.client
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HOST = "127.0.0.1"
ROUTE = "/mlflow"
_STATUS = {"state": "off", "detail": ""}               # off | starting | ready | failed
_GATEWAY = {"state": "off", "detail": ""}              # off | starting | ready | failed
_PROC: subprocess.Popen | None = None
_LOCK = threading.Lock()
_PAGE_SHOWN = threading.Event()


def _port() -> int:
    return int(os.getenv("KARTIFY_EMBED_MLFLOW_PORT") or 5000)


def status() -> dict:
    return dict(_STATUS)


def gateway_status() -> dict:
    """`ready` only when the guardrails are attached too, so the agent never uses a half-configured gateway."""
    return dict(_GATEWAY)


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
    trim_memory()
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


def trim_memory(every_s: float = 20) -> None:
    """Give freed memory back to the system (Linux). Python's allocator keeps it otherwise, and a free instance has 512 MB
    for two processes. Runs in a daemon thread in each of them."""
    if not sys.platform.startswith("linux"):
        return

    def loop():
        import ctypes
        import gc
        try:
            libc = ctypes.CDLL("libc.so.6")
        except OSError:
            return
        while True:
            time.sleep(every_s)
            gc.collect()
            libc.malloc_trim(0)
    threading.Thread(target=loop, name="trim-memory", daemon=True).start()


def _passphrase(home: Path) -> str:
    """Encrypts the gateway's stored key. Random per container, in a file only this user can read."""
    f = home / ".kek"
    if not f.exists():
        f.touch(mode=0o600)
        f.write_text(secrets.token_urlsafe(32))
    return f.read_text().strip()


def _setup_gateway() -> None:
    """Runs in a thread of the app, once the server answers. A failure leaves the agent on the direct route."""
    from kartify import config as C, gateway, llm
    if os.getenv("KARTIFY_EMBED_GATEWAY", "on").lower() != "on" or C.LLM_MODE not in ("auto", "gateway") or not C.openai_key():
        return
    _GATEWAY.update(state="starting", detail="")
    for attempt in range(3):
        try:
            gateway.setup(f"http://{HOST}:{_port()}", provider="openai", quiet=True)
            _GATEWAY.update(state="ready", detail="")
            break
        except Exception as exc:
            detail = str(exc).replace(C.openai_key(), "***")[:300]
            _GATEWAY.update(state="starting" if attempt < 2 else "failed", detail=f"{type(exc).__name__}: {detail}")
            print(f"[embedded-mlflow] gateway setup: {_GATEWAY['detail']}", file=sys.stderr, flush=True)
            time.sleep(5)
    llm.reset_mode()                                       # the next message goes through the gateway


def _supervise(restarts: int = 3) -> None:
    global _PROC
    # Visitors first: a free instance has 0.1 CPU, and starting both at once made the first page take 134 s, not 35 s.
    _PAGE_SHOWN.wait(timeout=float(os.getenv("KARTIFY_EMBED_MLFLOW_DELAY") or 120))

    home = Path(os.getenv("KARTIFY_RUNS_DIR") or "runs").resolve() / "embedded-mlflow"
    home.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items()
           if k not in ("OPENAI_API_KEY", "LANGWATCH_API_KEY", "MLFLOW_TRACKING_URI")}     # no credentials in its environment
    env.setdefault("MLFLOW_CRYPTO_KEK_PASSPHRASE", _passphrase(home))
    for attempt in range(restarts + 1):
        _STATUS.update(state="starting", detail="")
        with (home / "server.log").open("a") as out:
            _PROC = subprocess.Popen([sys.executable, "-m", "kartify.embedded_mlflow", str(home), str(_port())], env=env,
                                     stdout=out, stderr=subprocess.STDOUT, cwd=Path(__file__).resolve().parent.parent)
        while _PROC.poll() is None:
            if _STATUS["state"] == "starting" and _healthy(f"http://{HOST}:{_port()}/health"):
                _STATUS.update(state="ready")
                threading.Thread(target=_setup_gateway, name="embedded-gateway", daemon=True).start()
            time.sleep(2)
        _STATUS.update(state="failed", detail=f"MLflow exited with code {_PROC.returncode}; see {home / 'server.log'}")
        if _GATEWAY["state"] != "off":
            _GATEWAY.update(state="starting", detail="")
            from kartify import llm
            llm.reset_mode()                               # back to the direct route until it runs again
        print(f"[embedded-mlflow] {_STATUS['detail']} (attempt {attempt + 1})", file=sys.stderr, flush=True)
        time.sleep(5 * (attempt + 1))


def _serve(home: str, port: int) -> None:
    """Runs in the child: what `mlflow server --workers 1` does, without its parent process."""
    os.environ.update({"MLFLOW_SERVER_ENABLE_JOB_EXECUTION": "false", "MLFLOW_DISABLE_AGENT_HINT": "1"})
    # MLflow prices tokens with litellm when it is installed, which costs 270 MB on the first trace. Hiding it here makes
    # MLflow use its own price table; the scenario simulator (another process) still has litellm.
    sys.modules["litellm"] = None
    for unused in ("scipy", "sklearn", "pyarrow"):             # optional for MLflow, not needed to serve traces: 15 MB
        sys.modules[unused] = None
    trim_memory()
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
# Gateway settings may be read (names, guardrails, budget). Its stored key ("secrets") and model calls never.
_GATEWAY_READ = re.compile(r"ajax-api/3\.0/mlflow/gateway/(endpoints|guardrails|budgets|model-definitions|endpoints/bindings)/(list|get|list-for-endpoint|windows)|"
                           r"ajax-api/3\.0/mlflow/gateway/secrets/config")        # two yes/no flags the page needs, no values
_SEARCH_POST = re.compile(r"graphql|ajax-api/[23]\.\d/mlflow/.*(search|metrics|batchGet|batch-get|get-history-bulk)[\w-]*")
_PASS_REQUEST = ("accept", "accept-encoding", "content-type", "if-none-match", "if-modified-since", "range")
_PASS_RESPONSE = ("content-type", "content-encoding", "content-length", "content-disposition", "content-range", "cache-control",
                  "etag", "last-modified", "vary")
_MAX_BODY = 256 * 1024


def allowed(method: str, path: str) -> bool:
    """True only for requests that read data. Everything else (writes, gateway, assistant) is refused."""
    if method in ("GET", "HEAD") and _GATEWAY_READ.fullmatch(path):
        return True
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
