"""Agentic workflow patterns for composing the customer's reply.

Every pattern starts from the SAME evidence pack (order facts, the policy engine's decision, retrieved clauses), made by
code in the graph's `specialists` node, and ends with the SAME grader (the LLM critic, claim by claim, plus the code
verifier). Only the way the reply is composed changes, so patterns can be compared fairly, A/B tested, shadow tested
and tuned. The decision, the actions (return requests, tickets) and the guardrails stay in code, shared by all.

    critique_loop          Reflection: responder -> critic <-> reviser (bounded), best draft kept      (the default)
    single_pass            Zero-shot from evidence, graded once, no revision                          (the control)
    self_consistency       N drafts from different angles, each graded, the best one wins
    researcher_writer_critic  Researcher writes a brief, writer drafts from it, critic reviews, one fix
    expert_ensemble        Policy, logistics and customer-care experts in parallel, an aggregator writes
    debate                 Customer advocate vs policy guardian argue, a judge-writer settles it
    graph_of_thoughts      Generate thoughts, score and merge them as a graph, aggregate, refine
    reflexion              Lessons from earlier failures guide the draft; a failure writes a new lesson
    voyager                Skill library of verified replies: retrieve a skill, apply it, add new skills
    skill_builder          Build a procedural skill (SOP) per intent and decision, then follow it

Run one with `run(pattern_id, ctx)`. The graph's `compose` node calls it for every pattern except critique_loop,
which keeps its own nodes (responder, critique, revise) so the original graph and its docs stay as they are.
"""
from __future__ import annotations

import contextvars
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher

from kartify import agents as A, config as C, prompts as P, tracking
from kartify.llm import LLM, GuardrailBlocked, LLMError
from kartify.logging_setup import get_logger, preview

log = get_logger("kartify.patterns")


@dataclass(frozen=True)
class Pattern:
    id: str
    name: str
    family: str                  # the family in the design-pattern taxonomy
    idea: str
    flow: str                    # a Graphviz DOT body for the Admin page
    calls: str                   # model calls per turn
    cost: str                    # relative cost and latency
    best_for: str
    params: dict = field(default_factory=dict)
    learns: bool = False


PATTERNS: dict[str, Pattern] = {p.id: p for p in [
    Pattern("critique_loop", "Critique loop (default)", "Learning & reflection · Critique Loop",
            "The responder drafts; a critic checks every claim against the evidence; a reviser fixes the issues. Bounded "
            "by a revision budget, and the best draft is kept if none passes.",
            'evidence -> responder -> critic; critic -> reviser [label="fail"]; reviser -> critic; critic -> reply [label="pass"]',
            "2-6", "medium", "High-stakes replies where every claim must be right.", {"max_revisions": C.MAX_REVISIONS}),
    Pattern("single_pass", "Single pass", "Foundation · zero-shot with structured output",
            "One draft straight from the evidence, graded once, never revised. The cheapest pattern and the natural "
            "control arm for an A/B test.",
            "evidence -> responder -> grade -> reply", "2", "lowest", "Simple status questions; a baseline for experiments."),
    Pattern("self_consistency", "Self-consistency", "Foundation · reasoning (multiple paths, aggregate)",
            "Several drafts written from different angles, each graded by the critic; the best-scoring one wins and the "
            "agreement between drafts is reported.",
            'evidence -> {d1 d2 d3} [label="N angles"]; {d1 d2 d3} -> critic; critic -> "best of N" -> reply',
            "2N", "high", "Critical decisions where variance between drafts matters.", {"n": 3}),
    Pattern("researcher_writer_critic", "Researcher → writer → critic", "Multi-agent · specialized team",
            "A researcher reads the evidence and writes a brief (need, key points, must-say, avoid); the writer drafts "
            "from the brief; the critic reviews and the writer makes one fix.",
            'evidence -> researcher -> brief -> writer -> critic; critic -> writer [label="1 fix"]; critic -> reply',
            "3-5", "medium-high", "Long or tricky answers that need the right points in the right order.", {"max_fixes": 1}),
    Pattern("expert_ensemble", "Expert ensemble", "Multi-agent · expert ensemble / mixture of agents",
            "Policy, logistics and customer-care experts assess the case in parallel; an aggregator writes one reply that "
            "covers every expert's must-include points and avoids their risks.",
            'evidence -> {policy logistics care} [label="parallel"]; {policy logistics care} -> aggregator -> critic -> reply',
            "5", "high", "Cases that touch several areas at once (late + damaged + refund)."),
    Pattern("debate", "Debate", "Multi-agent · consensus (debate)",
            "A customer advocate argues for the most helpful answer; a policy guardian argues for the most exact one; "
            "after a rebuttal round a judge-writer writes the reply both can accept.",
            'evidence -> advocate; evidence -> guardian; advocate -> guardian [label="rebut" dir=both]; '
            '{advocate guardian} -> "judge-writer" -> critic -> reply',
            "4-6", "high", "Borderline cases: what can be offered vs what must not be promised.", {"rounds": 1}),
    Pattern("graph_of_thoughts", "Graph of thoughts", "Cognitive · search & exploration (GoT)",
            "Generate candidate thoughts from several angles, score each against the evidence, merge duplicates into "
            "graph nodes, order the kept nodes, aggregate them into a reply, then refine once if the critic finds issues.",
            'evidence -> {T1 T2 T3 T4 T5}; {T1 T2 T3 T4 T5} -> scorer; scorer -> "merge + order" -> aggregate -> critic -> reply',
            "4-5", "high", "Multi-part questions where the pieces of the answer must be combined.", {"k": 5}),
    Pattern("reflexion", "Reflexion", "Learning & reflection · Reflexion (episodic lessons)",
            "Lessons written after earlier failures (same intent and decision) are given to the writer. When a draft "
            "fails, the agent writes a new lesson for next time, then revises once with it.",
            'memory [shape=cylinder]; memory -> writer [label="lessons"]; evidence -> writer -> critic; '
            'critic -> reflect [label="fail"]; reflect -> memory; reflect -> writer',
            "2-4", "medium", "Recurring mistakes: the agent stops repeating them.", {"max_lessons": 3}, learns=True),
    Pattern("voyager", "Voyager skill library", "Learning & reflection · Voyager (lifelong skill library)",
            "Replies that passed every check become skills: a template plus a checklist, stored per intent and decision. "
            "The next similar turn retrieves the best skill and applies it; new situations add new skills (the curriculum).",
            'library [shape=cylinder]; library -> writer [label="best skill"]; evidence -> writer -> critic; '
            'critic -> "abstract skill" [label="pass, new"]; "abstract skill" -> library',
            "2-3", "medium (falls as the library grows)", "High-volume, repeating questions.", learns=True),
    Pattern("skill_builder", "Skill builder (SOP)", "Learning & reflection · skill build (procedural skills)",
            "Before answering, the agent looks up a procedural skill for this intent and decision: a short SOP with steps "
            "and pitfalls. If there is none it builds one from the policy, saves it, and follows it.",
            'sops [shape=cylinder]; sops -> writer [label="steps"]; evidence -> "build SOP" [label="none yet"]; '
            '"build SOP" -> sops; evidence -> writer -> critic -> reply',
            "2-3", "medium (low once built)", "Standardising how a team handles each kind of request.", learns=True),
]}
ORDER = list(PATTERNS)


@dataclass
class Ctx:
    llm: LLM
    ev: A.Evidence
    query: str
    history: list
    rule: str
    mood: str
    intent: str
    sink: list
    run_id: str
    params: dict = field(default_factory=dict)
    learn: bool = True
    steps: list = field(default_factory=list)

    @property
    def decision_code(self) -> str:
        return (self.ev.decision or {}).get("outcome", "none")

    def step(self, name: str, kind: str, summary: str, detail=None):
        self.steps.append({"name": name, "kind": kind, "summary": summary, "detail": detail})

    def evidence_vars(self) -> dict:
        return {"facts": self.ev.facts_text(), "decision": self.ev.decision_text(), "clauses": self.ev.clauses_text(),
                "requests": self.ev.requests_text() + self.ev.case_text()}


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Shared building blocks
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def _call(ctx: Ctx, role: str, node: str, purpose: str, prompt_name: str, schema: dict, schema_name: str, **vars_) -> dict:
    prompt = P.get(prompt_name).format(**vars_)
    return dict(ctx.llm.call(role, node, purpose, prompt, schema, schema_name, ctx.sink, ctx.run_id).parsed)


def write(ctx: Ctx, guidance: str, node: str = "writer") -> dict:
    """The responder with guidance from the earlier steps of a pattern."""
    return _call(ctx, "responder", node, "draft", "kartify-writer", P.RESPONDER_SCHEMA, "responder", mood=ctx.mood,
                 action_rule=ctx.rule, history=A.format_history(ctx.history), query=ctx.query,
                 guidance=guidance.strip() or "(none)", **ctx.evidence_vars())


def grade(ctx: Ctx, draft: dict, n: int, label: str = "critic") -> dict:
    """The same grader for every pattern: the LLM critic (claim by claim) plus the code verifier."""
    det = A.verify(draft["reply"], draft.get("citations", []), ctx.ev)
    try:
        crit = A.critique(ctx.llm, ctx.ev, ctx.query, draft["reply"], n, ctx.sink, ctx.run_id)
    except GuardrailBlocked:
        raise
    except LLMError as exc:
        crit = {"claims": [], "groundedness": 0.0, "precision": 0.0, "completeness": 0.0, "policy_ok": False,
                "issues": [f"critic unavailable: {exc}"[:200]]}
    ok = A.passes(crit, det)
    rec = {"n": n, "reply": draft["reply"], "citations": draft.get("citations", []),
           "asks_confirmation": draft.get("asks_confirmation", False), "crit": crit, "det_issues": det, "passed": ok,
           "score": round(A.score(crit, det), 3), "changes": draft.get("changes", [])}
    ctx.step(f"{label}#{n}", "grade", f"g={crit['groundedness']:.2f} p={crit['precision']:.2f} c={crit['completeness']:.2f} "
             f"policy={crit['policy_ok']} code_issues={len(det)} → {'PASS' if ok else 'FAIL'}", {"issues": det + crit["issues"]})
    return rec


def revise(ctx: Ctx, draft: dict, rec: dict, n: int, extra: str = "") -> dict:
    issues = rec["det_issues"] + rec["crit"]["issues"] + ([extra] if extra else [])
    d = A.revise(ctx.llm, ctx.ev, ctx.query, draft["reply"], issues or ["Match the evidence exactly."], ctx.rule, n,
                 ctx.sink, ctx.run_id)
    ctx.step(f"revise#{n}", "llm", "; ".join(d.get("changes", []))[:200] or preview(d["reply"], 120))
    return d


def parallel(fns: list) -> list:
    """Run independent model calls at the same time. Each task keeps the caller's context, so its MLflow spans stay
    under the current turn's trace."""
    if len(fns) == 1:
        return [fns[0]()]
    with ThreadPoolExecutor(max_workers=min(4, len(fns))) as pool:
        futs = [pool.submit(contextvars.copy_context().run, f) for f in fns]
        return [f.result() for f in futs]


def _draft(rec: dict) -> dict:
    return {"reply": rec["reply"], "citations": rec["citations"], "asks_confirmation": rec["asks_confirmation"]}


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Memories for the learning patterns (Reflexion lessons, Voyager skills, skill-builder SOPs)
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def _mem_db():
    from kartify import experiments
    conn = experiments._db()
    conn.execute("""CREATE TABLE IF NOT EXISTS pattern_memory (
        id TEXT PRIMARY KEY, kind TEXT, intent TEXT, decision TEXT, name TEXT, content TEXT, uses INTEGER DEFAULT 0,
        successes INTEGER DEFAULT 0, created_at TEXT, updated_at TEXT, source TEXT DEFAULT 'local')""")
    return conn


def memories(kind: str | None = None, intent: str | None = None, decision: str | None = None, limit: int = 200) -> list[dict]:
    q, args = "SELECT * FROM pattern_memory WHERE 1=1", []
    for col, val in (("kind", kind), ("intent", intent), ("decision", decision)):
        if val:
            q += f" AND {col}=?"
            args.append(val)
    with _mem_db() as conn:
        rows = [dict(r) for r in conn.execute(q + " ORDER BY successes DESC, updated_at DESC LIMIT ?", args + [limit])]
    for r in rows:
        r["content"] = json.loads(r["content"])
    return rows


def remember(kind: str, intent: str, decision: str, name: str, content: dict) -> str:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    mid = f"{kind[:3].upper()}-{uuid.uuid4().hex[:6]}"
    with _mem_db() as conn:
        conn.execute("INSERT INTO pattern_memory VALUES (?,?,?,?,?,?,0,0,?,?,'local')",
                     (mid, kind, intent, decision, name[:120], json.dumps(content), now, now))
    return mid


def _used(mid: str, success: bool):
    with _mem_db() as conn:
        conn.execute("UPDATE pattern_memory SET uses=uses+1, successes=successes+?, updated_at=? WHERE id=?",
                     (int(success), datetime.now(timezone.utc).isoformat(timespec="seconds"), mid))


def forget(kind: str | None = None):
    with _mem_db() as conn:
        conn.execute("DELETE FROM pattern_memory" + (" WHERE kind=?" if kind else ""), (kind,) if kind else ())


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# The patterns
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def p_critique_loop(ctx: Ctx) -> list[dict]:
    draft = A.respond(ctx.llm, ctx.ev, ctx.query, ctx.history, ctx.rule, ctx.sink, ctx.run_id, ctx.mood)
    ctx.step("responder", "llm", preview(draft["reply"], 140))
    recs = [grade(ctx, draft, 1)]
    for n in range(1, int(ctx.params.get("max_revisions", C.MAX_REVISIONS)) + 1):
        if recs[-1]["passed"]:
            break
        draft = revise(ctx, draft, recs[-1], n)
        recs.append(grade(ctx, draft, n + 1))
    return recs


def p_single_pass(ctx: Ctx) -> list[dict]:
    draft = A.respond(ctx.llm, ctx.ev, ctx.query, ctx.history, ctx.rule, ctx.sink, ctx.run_id, ctx.mood)
    ctx.step("responder", "llm", preview(draft["reply"], 140))
    return [grade(ctx, draft, 1)]


ANGLES = ["Lead with the decision's outcome, then the conditions.",
          "Lead with what the customer can do next, then why.",
          "Be as brief as possible while keeping every condition and amount.",
          "Acknowledge the customer's situation first, then answer.",
          "Answer the literal question first, then add only what the decision says they must know."]


def p_self_consistency(ctx: Ctx) -> list[dict]:
    n = max(2, min(5, int(ctx.params.get("n", 3))))
    drafts = parallel([lambda a=a, i=i: write(ctx, f"Angle {i + 1}: {a}", f"path#{i + 1}") for i, a in enumerate(ANGLES[:n])])
    for i, d in enumerate(drafts):
        ctx.step(f"path#{i + 1}", "llm", preview(d["reply"], 120), {"angle": ANGLES[i]})
    recs = parallel([lambda d=d, i=i: grade(ctx, d, i + 1, "vote") for i, d in enumerate(drafts)])
    sims = [SequenceMatcher(None, drafts[i]["reply"], drafts[j]["reply"]).ratio() for i in range(n) for j in range(i + 1, n)]
    best = max(recs, key=lambda r: (r["passed"], r["score"]))
    ctx.step("aggregate", "code", f"best = path#{best['n']} (score {best['score']}); agreement between paths "
             f"{sum(sims) / len(sims):.2f}; {sum(r['passed'] for r in recs)}/{n} passed")
    return sorted(recs, key=lambda r: r is best)            # the chosen one last


def p_researcher_writer_critic(ctx: Ctx) -> list[dict]:
    brief = _call(ctx, "critic", "researcher", "brief", "kartify-researcher", P.RESEARCH_SCHEMA, "research",
                  history=A.format_history(ctx.history), query=ctx.query, **ctx.evidence_vars())
    ctx.step("researcher", "llm", brief["customer_need"], brief)
    guidance = (f"Customer need: {brief['customer_need']}\nKey points: " + "; ".join(
        f"{k['point']} [{','.join(k['evidence_ids'])}]" for k in brief["key_points"]) + "\nMust say: " +
        "; ".join(brief["must_say"]) + "\nAvoid: " + "; ".join(brief["avoid"]))
    draft = write(ctx, guidance)
    ctx.step("writer", "llm", preview(draft["reply"], 140))
    recs = [grade(ctx, draft, 1)]
    for n in range(1, int(ctx.params.get("max_fixes", 1)) + 1):
        if recs[-1]["passed"]:
            break
        draft = revise(ctx, draft, recs[-1], n, extra=f"Keep the brief's must-say points: {'; '.join(brief['must_say'])}")
        recs.append(grade(ctx, draft, n + 1))
    return recs


def p_expert_ensemble(ctx: Ctx) -> list[dict]:
    keys = list(P.EXPERTS)
    views = parallel([lambda k=k: _call(ctx, "critic", f"expert.{k}", "assess", "kartify-expert", P.EXPERT_SCHEMA, "expert",
                                        expert=P.EXPERTS[k][0], focus=P.EXPERTS[k][1], history=A.format_history(ctx.history),
                                        query=ctx.query, **ctx.evidence_vars()) for k in keys])
    for k, v in zip(keys, views):
        ctx.step(f"expert.{k}", "llm", f"{P.EXPERTS[k][0]} ({v['confidence']:.2f}): {preview(v['assessment'], 120)}", v)
    guidance = "\n".join(f"{P.EXPERTS[k][0]} (confidence {v['confidence']:.2f}): {v['assessment']} Must include: "
                         f"{'; '.join(v['must_include']) or '-'}. Risks: {'; '.join(v['risks']) or '-'}."
                         for k, v in zip(keys, views))
    draft = write(ctx, "Combine the expert panel's views into ONE reply:\n" + guidance, "aggregator")
    ctx.step("aggregator", "llm", preview(draft["reply"], 140))
    recs = [grade(ctx, draft, 1)]
    if not recs[-1]["passed"]:
        draft = revise(ctx, draft, recs[-1], 1)
        recs.append(grade(ctx, draft, 2))
    return recs


def p_debate(ctx: Ctx) -> list[dict]:
    def argue(side: str, rnd: int, other: dict | None):
        name, stance = P.DEBATE_SIDES[side]
        reb = "" if not other else (f"\nThe other side said: {other['position']} Arguments: {'; '.join(other['arguments'])}. "
                                    "Rebut what is wrong and concede what is right.")
        return _call(ctx, "critic", f"debate.{side}#{rnd}", "argue", "kartify-debater", P.DEBATE_SCHEMA, "debate", side=name,
                     stance=stance, round=rnd, rebuttal=reb, query=ctx.query, **ctx.evidence_vars())
    adv, gua = parallel([lambda: argue("advocate", 1, None), lambda: argue("guardian", 1, None)])
    for rnd in range(2, int(ctx.params.get("rounds", 1)) + 2):
        adv, gua = parallel([lambda a=gua: argue("advocate", rnd, a), lambda g=adv: argue("guardian", rnd, g)])
    ctx.step("advocate", "llm", preview(adv["position"], 140), adv)
    ctx.step("guardian", "llm", preview(gua["position"], 140), gua)
    guidance = (f"Customer advocate: {adv['position']} ({'; '.join(adv['arguments'])}). Concedes: {'; '.join(adv['concessions'])}\n"
                f"Policy guardian: {gua['position']} ({'; '.join(gua['arguments'])}). Concedes: {'; '.join(gua['concessions'])}\n"
                "As the judge, write the reply that keeps everything the guardian requires and every option the advocate "
                "shows the evidence allows.")
    draft = write(ctx, guidance, "judge")
    ctx.step("judge-writer", "llm", preview(draft["reply"], 140))
    recs = [grade(ctx, draft, 1)]
    if not recs[-1]["passed"]:
        draft = revise(ctx, draft, recs[-1], 1)
        recs.append(grade(ctx, draft, 2))
    return recs


def p_graph_of_thoughts(ctx: Ctx) -> list[dict]:
    k = max(3, min(7, int(ctx.params.get("k", 5))))
    th = _call(ctx, "critic", "got.generate", "thoughts", "kartify-thoughts", P.THOUGHTS_SCHEMA, "thoughts", k=k,
               history=A.format_history(ctx.history), query=ctx.query, **ctx.evidence_vars())["thoughts"]
    ctx.step("generate", "llm", f"{len(th)} thoughts: " + " | ".join(f"{t['id']} {t['angle']}" for t in th), th)
    listing = "\n".join(f"{t['id']} ({t['angle']}): {t['thought']} [{','.join(t['evidence_ids'])}]" for t in th)
    sc = _call(ctx, "critic", "got.score", "score", "kartify-thought-scorer", P.THOUGHT_SCORE_SCHEMA, "thought_scores",
               thoughts=listing, query=ctx.query, **ctx.evidence_vars())
    by_id = {t["id"]: t["thought"] for t in th}
    for i, m in enumerate(sc["merges"], 1):
        by_id[f"M{i}"] = m["merged"]
    kept = {s["id"] for s in sc["scores"] if s["keep"] and s["supported"]}
    merged_away = {i for m in sc["merges"] for i in m["ids"]}
    order = [i for i in sc["order"] if i in by_id and (i.startswith("M") or (i in kept and i not in merged_away))]
    ctx.step("score + merge", "llm", f"kept {sorted(kept)} · merges {len(sc['merges'])} · order {order}",
             {"scores": sc["scores"], "merges": sc["merges"], "order": order})
    graph = "\n".join(f"{n}. {by_id[i]}" for n, i in enumerate(order, 1)) or listing
    draft = write(ctx, "Aggregate these thought nodes, in this order, into one reply:\n" + graph, "got.aggregate")
    ctx.step("aggregate", "llm", preview(draft["reply"], 140))
    recs = [grade(ctx, draft, 1)]
    if not recs[-1]["passed"]:
        draft = revise(ctx, draft, recs[-1], 1)
        recs.append(grade(ctx, draft, 2))
    return recs


def p_reflexion(ctx: Ctx) -> list[dict]:
    lessons = memories("lesson", ctx.intent, ctx.decision_code)[: int(ctx.params.get("max_lessons", 3))]
    ctx.step("recall", "memory", f"{len(lessons)} lesson(s) for {ctx.intent}/{ctx.decision_code}",
             [x["content"]["lesson"] for x in lessons])
    guidance = "Lessons from earlier attempts:\n" + "\n".join(f"- {x['content']['lesson']}" for x in lessons) if lessons else ""
    draft = write(ctx, guidance)
    ctx.step("writer", "llm", preview(draft["reply"], 140))
    recs = [grade(ctx, draft, 1)]
    for x in lessons:
        _used(x["id"], recs[0]["passed"])
    if not recs[-1]["passed"]:
        issues = recs[-1]["det_issues"] + recs[-1]["crit"]["issues"]
        refl = _call(ctx, "critic", "reflect", "lesson", "kartify-reflector", P.REFLECTION_SCHEMA, "reflection",
                     intent=ctx.intent, decision_code=ctx.decision_code, reply=draft["reply"],
                     issues="\n".join(f"- {i}" for i in issues) or "- (none listed)")
        saved = remember("lesson", ctx.intent, ctx.decision_code, refl["lesson"][:80], refl) if ctx.learn else None
        ctx.step("reflect", "memory", f"new lesson{' saved ' + saved if saved else ' (not saved: learning off)'}: "
                 f"{preview(refl['lesson'], 140)}", refl)
        draft = revise(ctx, draft, recs[-1], 1, extra=f"Lesson: {refl['lesson']}")
        recs.append(grade(ctx, draft, 2))
    return recs


def p_voyager(ctx: Ctx) -> list[dict]:
    skills = memories("skill", ctx.intent, ctx.decision_code)
    skill = skills[0] if skills else None
    if skill:
        c = skill["content"]
        ctx.step("retrieve skill", "memory", f"{skill['id']} '{c['name']}' (used {skill['uses']}×, {skill['successes']} passed)", c)
        guidance = (f"Apply this verified skill. Template: {c['template']}\nChecklist: {'; '.join(c['checklist'])}\n"
                    "Fill every <placeholder> from the evidence only.")
    else:
        ctx.step("retrieve skill", "memory", f"no skill yet for {ctx.intent}/{ctx.decision_code}: exploring (curriculum)")
        guidance = ""
    draft = write(ctx, guidance)
    ctx.step("writer", "llm", preview(draft["reply"], 140))
    recs = [grade(ctx, draft, 1)]
    if skill:
        _used(skill["id"], recs[0]["passed"])
    if not recs[-1]["passed"]:
        draft = revise(ctx, draft, recs[-1], 1)
        recs.append(grade(ctx, draft, 2))
    if recs[-1]["passed"] and not skill and ctx.learn:
        new = _call(ctx, "critic", "skill.abstract", "skill", "kartify-skill-abstractor", P.SKILL_SCHEMA, "skill",
                    intent=ctx.intent, decision_code=ctx.decision_code, query=ctx.query, reply=recs[-1]["reply"])
        mid = remember("skill", ctx.intent, ctx.decision_code, new["name"], new)
        ctx.step("add skill", "memory", f"{mid} '{new['name']}' added to the library", new)
    return recs


def p_skill_builder(ctx: Ctx) -> list[dict]:
    sops = memories("sop", ctx.intent, ctx.decision_code)
    if sops:
        sop, mid = sops[0]["content"], sops[0]["id"]
        ctx.step("load SOP", "memory", f"{mid} '{sop['name']}' ({len(sop['steps'])} steps)", sop)
    else:
        sop = _call(ctx, "critic", "sop.build", "sop", "kartify-sop-builder", P.SOP_SCHEMA, "sop", intent=ctx.intent,
                    decision_code=ctx.decision_code, clauses=ctx.ev.clauses_text())
        mid = remember("sop", ctx.intent, ctx.decision_code, sop["name"], sop) if ctx.learn else None
        ctx.step("build SOP", "memory", f"built '{sop['name']}'" + (f", saved as {mid}" if mid else " (not saved: learning off)"), sop)
    guidance = (f"Follow this procedure ({sop['name']}):\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(sop["steps"], 1))
                + "\nPitfalls: " + "; ".join(sop["pitfalls"]))
    draft = write(ctx, guidance)
    ctx.step("writer", "llm", preview(draft["reply"], 140))
    recs = [grade(ctx, draft, 1)]
    if mid:
        _used(mid, recs[0]["passed"])
    if not recs[-1]["passed"]:
        draft = revise(ctx, draft, recs[-1], 1)
        recs.append(grade(ctx, draft, 2))
    return recs


IMPL = {"critique_loop": p_critique_loop, "single_pass": p_single_pass, "self_consistency": p_self_consistency,
        "researcher_writer_critic": p_researcher_writer_critic, "expert_ensemble": p_expert_ensemble, "debate": p_debate,
        "graph_of_thoughts": p_graph_of_thoughts, "reflexion": p_reflexion, "voyager": p_voyager,
        "skill_builder": p_skill_builder}


def totals(calls: list) -> dict:
    return {"llm_calls": len(calls), "input_tokens": sum(int(c.usage.get("input_tokens", 0)) for c in calls),
            "output_tokens": sum(int(c.usage.get("output_tokens", 0)) for c in calls),
            "llm_seconds": round(sum(c.duration_s for c in calls), 1)}


def run(pattern_id: str, ctx: Ctx) -> dict:
    """Compose a reply with one pattern. Returns the shape the graph's guard node and the Admin page use:
    draft, drafts (graded records, the chosen one last), crit (with det_issues and passed), revisions, steps, latency_s,
    totals, error. GuardrailBlocked is raised to the caller (the graph hands the conversation over)."""
    p = PATTERNS[pattern_id]
    t0 = time.perf_counter()
    before = len(ctx.sink)
    out = {"pattern": pattern_id, "draft": {}, "drafts": [], "crit": {}, "revisions": 0, "steps": ctx.steps, "error": ""}
    with tracking.span(f"pattern.{pattern_id}", "CHAIN", inputs={"pattern": p.name, "query": ctx.query},
                       attributes={"kartify.pattern": pattern_id, "kartify.pattern_family": p.family}) as sp:
        try:
            recs = IMPL[pattern_id](ctx)
            best = recs[-1] if recs[-1]["passed"] else max(recs, key=lambda r: r["score"])
            out.update(draft=_draft(best), drafts=recs, revisions=max(0, len(recs) - 1) if pattern_id != "self_consistency" else 0,
                       crit={**best["crit"], "det_issues": best["det_issues"], "passed": best["passed"]})
        except GuardrailBlocked:
            raise
        except LLMError as exc:
            out["error"] = str(exc)[:500]
            log.warning("pattern %s failed: %s", pattern_id, preview(exc, 200))
        out["latency_s"] = round(time.perf_counter() - t0, 2)
        out["totals"] = totals(ctx.sink[before:])
        sp.set_outputs({"reply": out["draft"].get("reply", ""), "passed": out["crit"].get("passed"), "error": out["error"],
                        "steps": [f"{s['name']}: {s['summary']}" for s in ctx.steps]})
    return out


def describe(pattern_id: str) -> dict:
    p = PATTERNS[pattern_id]
    return {"id": p.id, "name": p.name, "family": p.family, "calls": p.calls, "cost": p.cost}


def dot(pattern_id: str) -> str:
    p = PATTERNS[pattern_id]
    return ('digraph { rankdir=LR; bgcolor="transparent"; node [shape=box style="rounded,filled" fillcolor="#FFF1E6" '
            'color="#EA580C" fontname="Helvetica" fontsize=11]; edge [color="#64748B" fontsize=9 fontname="Helvetica"]; '
            'evidence [fillcolor="#E0F2FE" color="#0E7490"]; reply [fillcolor="#DCFCE7" color="#0B8A6F"]; ' + p.flow + " }")
