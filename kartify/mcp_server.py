"""Kartify's own MCP server: three READ-ONLY tools, served by the app at /mcp (Streamable HTTP, stateless JSON).

    claude mcp add --transport http kartify http://localhost:8501/mcp        # or https://<app>.onrender.com/mcp

The tools are the functions the agent itself uses, so every MCP client gets the same facts and the same decisions.
Nothing here writes: creating a return still needs the chat, the customer's "yes" and, above $100, a human.
It is a small JSON-RPC handler instead of a framework because the free Render instance has no memory to spare.
"""
from __future__ import annotations

import json
from urllib.parse import urlparse

from kartify import policy_rag, refund_engine, store, tracking

NAME, VERSION = "io.github.abhikanap/kartify-support", "1.0.0"
PROTOCOLS = ("2025-06-18", "2025-03-26")
MAX_BODY = 64 * 1024
READ_ONLY = {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False}


def _schema(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


_OWNER = {"customer_id": {"type": "string", "description": "Customer ID, e.g. C1010"},
          "order_id": {"type": "string", "description": "Order ID, e.g. O40327"}}
TOOLS = [
    {"name": "get_order_facts", "description": "Status, dates and amounts of one order, with the date arithmetic already done. "
     "The order is only returned to the customer who owns it.",
     "inputSchema": _schema(_OWNER, ["customer_id", "order_id"]), "annotations": READ_ONLY},
    {"name": "check_eligibility", "description": "Kartify's decision on a return, refund, replacement, warranty claim, "
     "cancellation, late delivery or payment problem, with the policy clauses behind it. Only decides; creates nothing.",
     "inputSchema": _schema({**_OWNER,
        "request": {"type": "string", "enum": ["return", "refund", "replacement", "warranty", "cancel", "delivery", "payment"]},
        "reason": {"type": "string", "enum": ["defective", "damaged", "wrong_item", "change_of_mind", "not_received", "late",
                                              "charged", "unknown", "none"], "default": "unknown"},
        "item_opened": {"type": "string", "enum": ["yes", "no", "unknown"], "default": "unknown"}},
        ["customer_id", "order_id", "request"]), "annotations": READ_ONLY},
    {"name": "search_policy", "description": "The policy clauses that best match a question, with their IDs for citing.",
     "inputSchema": _schema({"query": {"type": "string", "maxLength": 500}, "k": {"type": "integer", "minimum": 1, "maximum": 8, "default": 4}},
                            ["query"]), "annotations": READ_ONLY},
]


class BadArguments(ValueError):
    pass


def _check(tool: dict, args) -> dict:
    props, required = tool["inputSchema"]["properties"], tool["inputSchema"]["required"]
    if not isinstance(args, dict) or (extra := set(args) - set(props)):
        raise BadArguments("unknown argument: " + ", ".join(sorted(extra)) if isinstance(args, dict) else "arguments must be an object")
    out = {k: p["default"] for k, p in props.items() if "default" in p}
    for k, v in args.items():
        p = props[k]
        if p["type"] == "string" and (not isinstance(v, str) or len(v) > p.get("maxLength", 64)):
            raise BadArguments(f"{k} must be a short string")
        if p["type"] == "integer" and (type(v) is not int or not p["minimum"] <= v <= p["maximum"]):
            raise BadArguments(f"{k} must be between {p['minimum']} and {p['maximum']}")
        if "enum" in p and v not in p["enum"]:
            raise BadArguments(f"{k} must be one of {', '.join(p['enum'])}")
        out[k] = v
    if missing := [k for k in required if not out.get(k)]:
        raise BadArguments("missing: " + ", ".join(missing))
    return out


def call_tool(name: str, arguments: dict | None) -> dict:
    tool = next((t for t in TOOLS if t["name"] == name), None)
    if not tool:
        raise BadArguments(f"unknown tool {name}")
    a = _check(tool, arguments or {})
    with tracking.span(f"mcp.{name}", "TOOL", inputs=a, attributes={"kartify.via": "mcp"}) as sp:
        if name == "search_policy":
            out = {"clauses": policy_rag.search(a["query"], k=a["k"])}
        else:
            order = store.fetch_order(a["order_id"], a["customer_id"])
            if not order:
                raise BadArguments("no such order for this customer")
            if name == "get_order_facts":
                out = {"facts": store.order_facts(order)}
            else:
                out = {"decision": refund_engine.decide(order, a["request"], a["reason"], a["item_opened"]).as_dict()}
        out = json.loads(json.dumps(out, default=str))
        sp.set_outputs(out)
    return out


def handle(msg: dict) -> dict | None:
    """One JSON-RPC message in, the reply out (None for a notification)."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
    if "id" not in msg:
        return None
    method, params = msg["method"], msg.get("params") if isinstance(msg.get("params"), dict) else {}
    reply = {"jsonrpc": "2.0", "id": msg["id"]}
    if method == "initialize":
        asked = params.get("protocolVersion")
        return {**reply, "result": {"protocolVersion": asked if asked in PROTOCOLS else PROTOCOLS[0],
                                    "capabilities": {"tools": {}}, "serverInfo": {"name": NAME, "version": VERSION},
                                    "instructions": "Read-only Kartify order facts, eligibility decisions and policy clauses."}}
    if method == "ping":
        return {**reply, "result": {}}
    if method == "tools/list":
        return {**reply, "result": {"tools": TOOLS}}
    if method == "tools/call":
        try:
            out = call_tool(str(params.get("name")), params.get("arguments"))
            return {**reply, "result": {"content": [{"type": "text", "text": json.dumps(out)}], "structuredContent": out, "isError": False}}
        except BadArguments as exc:                        # the model can read this and correct itself
            return {**reply, "result": {"content": [{"type": "text", "text": str(exc)}], "isError": True}}
    return {**reply, "error": {"code": -32601, "message": f"Method not found: {method}"}}


async def endpoint(request):
    """The Starlette route for /mcp."""
    from starlette.concurrency import run_in_threadpool
    from starlette.responses import JSONResponse, Response

    origin = request.headers.get("origin")
    if origin and urlparse(origin).netloc != request.headers.get("host"):      # DNS-rebinding protection (MCP spec)
        return JSONResponse({"error": "origin not allowed"}, status_code=403)
    if request.method != "POST":
        return Response(status_code=405, headers={"Allow": "POST"})            # stateless: no server-sent stream
    body = b""
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BODY:
            return JSONResponse({"error": "request too large"}, status_code=413)
    try:
        msg = json.loads(body)
    except ValueError:
        return JSONResponse({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}, status_code=400)
    reply = await run_in_threadpool(handle, msg)
    return JSONResponse(reply) if reply is not None else Response(status_code=202)
