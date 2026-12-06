"""Kartify Support: a multi-agent customer-support system for the GL-LLMOps Week-1 case study.

Modules, in the order a request meets them:
    config        settings (env overridable)
    llm           model access: MLflow AI Gateway, local Codex CLI or OpenAI-compatible API
    store         order data (read-only) + operations data (return requests, tickets)
    policy_rag    policy documents -> clauses -> BM25 retrieval
    refund_engine deterministic returns / refunds / warranty decisions with clause citations
    prompts       prompt templates + JSON schemas (versioned, registered in MLflow)
    agents        the sub-agents (router, specialists, responder, critic, reviser, guard, case writer)
    graph         the LangGraph workflow, the turn trace and run_turn()
    tracking      MLflow experiments, session runs, spans and feedback
    gateway       MLflow AI Gateway setup: secrets, models, endpoints, guardrails, budget
    bridge        Codex CLI as an OpenAI-compatible HTTP provider (with tool-call emulation)
    services      start / stop the local MLflow server and the bridge
"""
__version__ = "2.0.0"
