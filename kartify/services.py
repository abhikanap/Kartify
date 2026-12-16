"""Start / stop the local stack: the MLflow server (tracking + UI + AI Gateway + prompt registry) and the Codex bridge.

    python -m kartify.services up        # start both, then configure the gateway (idempotent)
    python -m kartify.services status
    python -m kartify.services down      # stop exactly the processes we started, then check the ports are free

Process ids go to runs/lab/services.json, so `down` never touches anything else.
"""
from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from kartify import config as C

LAB = C.RUNS_DIR / "lab"
STATE = LAB / "services.json"


def private_value(path: Path) -> str:
    """A random local value in a mode-600 file (NOT a credential): the gateway's KEK passphrase, the bridge token."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_urlsafe(32), encoding="utf-8")
        path.chmod(0o600)
    return path.read_text(encoding="utf-8").strip()


def bridge_token() -> str:
    return private_value(LAB / ".bridge_token")


def _busy(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def _ours(pid: int) -> bool:
    try:
        cmd = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True).stdout
    except OSError:
        return False
    return ("mlflow" in cmd and "server" in cmd) or "kartify.bridge" in cmd


def _load() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def _save(d: dict):
    LAB.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(d, indent=2))


def _wait(url: str, proc, log: Path, timeout: float):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"{log.name} exited:\n" + log.read_text()[-1500:])
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError(f"{url} not healthy after {timeout:.0f}s; see {log}")


def _start(name: str, cmd: list, port: int, env: dict, timeout: float) -> dict:
    state = _load()
    old = state.get(name)
    if old and _ours(old["pid"]) and _busy(port):
        print(f"↺ {name} already running (pid {old['pid']}, port {port})")
        return old
    if _busy(port):
        raise RuntimeError(f"Port {port} is used by another program. Set KARTIFY_MLFLOW_PORT / KARTIFY_BRIDGE_PORT.")
    log = LAB / f"{name}.log"
    LAB.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True,
                            cwd=str(C.ROOT))
    _wait(f"http://127.0.0.1:{port}/health", proc, log, timeout)
    state[name] = {"pid": proc.pid, "port": port, "log": str(log), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    _save(state)
    print(f"✅ {name} started (pid {proc.pid}) http://127.0.0.1:{port}")
    return state[name]


def mlflow_env() -> dict:
    # the server needs no provider key in its environment: the gateway keeps it as an encrypted secret
    return {**{k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"},
            "MLFLOW_CRYPTO_KEK_PASSPHRASE": private_value(LAB / ".mlflow_kek"),   # encrypts the gateway's stored secrets
            "MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS": "true",                 # upstream is the bridge on 127.0.0.1
            "MLFLOW_GATEWAY_API_BASE_ALLOWED_SCHEMES": "https,http",             # plain http on loopback only
            "MLFLOW_GATEWAY_BUDGET_REFRESH_INTERVAL": "5",
            "MLFLOW_DISABLE_AGENT_HINT": "1"}


def start_mlflow() -> str:
    cmd = [sys.executable, "-m", "mlflow", "server", "--backend-store-uri", f"sqlite:///{(LAB / 'mlflow.db').resolve()}",
           "--artifacts-destination", str((LAB / "artifacts").resolve()), "--host", "127.0.0.1", "--port", str(C.MLFLOW_PORT)]
    _start("mlflow-server", cmd, C.MLFLOW_PORT, mlflow_env(), 180)
    return f"http://127.0.0.1:{C.MLFLOW_PORT}"


def start_bridge() -> str:
    bridge_token()
    env = {**os.environ, "PYTHONPATH": str(C.ROOT)}
    cmd = [sys.executable, "-m", "kartify.bridge", "--port", str(C.BRIDGE_PORT), "--token-file", str((LAB / ".bridge_token").resolve())]
    _start("codex-bridge", cmd, C.BRIDGE_PORT, env, 120)
    return f"http://127.0.0.1:{C.BRIDGE_PORT}/v1"


def stop_all() -> list[dict]:
    rows, state = [], _load()
    for name, info in state.items():
        pid, port = info["pid"], info["port"]
        action = "not running"
        if _ours(pid):
            os.killpg(pid, 15)
            for _ in range(40):
                if not _ours(pid) and not _busy(port):
                    break
                time.sleep(0.25)
            if _ours(pid) or _busy(port):
                try:
                    os.killpg(pid, 9)
                except ProcessLookupError:
                    pass
                time.sleep(1)
            action = "stopped"
        rows.append({"service": name, "pid": pid, "port": port, "action": action, "port_free": not _busy(port)})
    _save({})
    return rows


def main(argv):
    cmd = argv[0] if argv else "status"
    if cmd == "up":
        uri = start_mlflow()
        provider = os.getenv("KARTIFY_GATEWAY_PROVIDER", "codex")
        if provider == "codex":
            start_bridge()
        from kartify import gateway
        gateway.setup(uri, provider=provider)
        print(f"\nMLflow UI: {uri}\nexport MLFLOW_TRACKING_URI={uri}")
    elif cmd == "down":
        for r in stop_all():
            print(r)
    else:
        print(json.dumps({n: {**i, "alive": _ours(i["pid"]), "port_busy": _busy(i["port"])} for n, i in _load().items()}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
