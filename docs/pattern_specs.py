"""What the pattern pages teach: the flow diagram of each workflow pattern, and its documentation.

Used by docs/build_pattern_docs.py. The flows are checked at build time against the step names the patterns really
record (docs/patterns/atlas.json), so a renamed step fails the build instead of silently breaking the replays.

Node kinds: input (the evidence pack), llm (a model call that writes or reasons), grade (the shared critic + code
verifier), code (plain Python), memory (the learning patterns' store), out (the reply handed to the guard).
"""
from __future__ import annotations

# ── flows ────────────────────────────────────────────────────────────────────────────────────────────────────────
# nodes: id -> (label, kind, x, y, what it does). Step names map to nodes by exact id, then without "#n", then ALIAS.
# edges: (from, to, label, bend). bend > 0 curves the arrow (pixels), so a loop back does not cover the way forward.
ALIAS = {"vote": "critic", "revise": "reviser", "critic": "critic"}

_EV = ("evidence pack", "input", 90, 190, "Made by code in the graph's specialists node before any pattern runs: order facts "
       "(F1…), the policy engine's decision (D1) and the retrieved policy clauses. Every pattern starts from exactly this.")
_CRITIC = ("critic + verifier", "grade", 0, 0, "The shared grader. The LLM critic checks every claim against the evidence and "
           "scores groundedness, precision and completeness; the code verifier checks amounts, dates, order ids and "
           "citations. A draft passes only when both agree.")
_REVISER = ("reviser", "llm", 0, 0, "Rewrites the draft to fix exactly the issues the grader listed (code issues first), "
            "keeping everything that was right.")
_REPLY = ("reply → guard", "out", 0, 0, "The chosen draft goes to the graph's guard node (output guardrails), then to the "
          "customer. If no draft passed, the best-scoring one is kept and the guard decides.")


def _n(base, x, y, label=None, what=None):
    lab, kind, _, _, w = base
    return (label or lab, kind, x, y, what or w)


FLOWS: dict[str, dict] = {
    "critique_loop": {
        "nodes": {"evidence": _EV,
                  "responder": ("responder", "llm", 330, 190, "Writes the first draft from the evidence, citing evidence ids."),
                  "critic": _n(_CRITIC, 580, 190), "reviser": _n(_REVISER, 580, 330),
                  "reply": _n(_REPLY, 860, 190)},
        "edges": [("evidence", "responder", "", 0), ("responder", "critic", "draft", 0), ("critic", "reply", "pass", 0),
                  ("critic", "reviser", "fail", -40), ("reviser", "critic", "re-grade", -40)],
    },
    "single_pass": {
        "nodes": {"evidence": _EV,
                  "responder": ("responder", "llm", 350, 190, "Writes one draft from the evidence. There is no second chance."),
                  "critic": _n(_CRITIC, 610, 190, what="Grades the draft once, so the result can be compared with every other "
                               "pattern. Nothing is revised: a failed draft goes to the guard as it is."),
                  "reply": _n(_REPLY, 870, 190)},
        "edges": [("evidence", "responder", "", 0), ("responder", "critic", "draft", 0), ("critic", "reply", "pass or fail", 0)],
    },
    "self_consistency": {
        "nodes": {"evidence": _EV,
                  "path#1": ("path 1 · outcome first", "llm", 330, 70, "Writes a draft that leads with the decision's outcome."),
                  "path#2": ("path 2 · next step first", "llm", 330, 190, "Writes a draft that leads with what the customer can do."),
                  "path#3": ("path 3 · shortest", "llm", 330, 310, "Writes the briefest draft that keeps every condition."),
                  "critic": _n(_CRITIC, 580, 190, "critic votes", "Grades each path separately (in parallel). Every path gets "
                               "the same critic and code verifier."),
                  "aggregate": ("pick best + agreement", "code", 800, 190, "Plain code: the passing draft with the highest score "
                                "wins; it also reports how similar the drafts were (agreement)."),
                  "reply": _n(_REPLY, 960, 330)},
        "edges": [("evidence", "path#1", "angle 1", 0), ("evidence", "path#2", "angle 2", 0), ("evidence", "path#3", "angle 3", 0),
                  ("path#1", "critic", "", 0), ("path#2", "critic", "", 0), ("path#3", "critic", "", 0),
                  ("critic", "aggregate", "N grades", 0), ("aggregate", "reply", "best", 0)],
    },
    "researcher_writer_critic": {
        "nodes": {"evidence": _EV,
                  "researcher": ("researcher", "llm", 300, 190, "Reads the evidence and writes a brief: the customer's need, the "
                                 "key points with their evidence ids, what must be said and what to avoid."),
                  "writer": ("writer", "llm", 520, 190, "Drafts the reply from the brief and the evidence."),
                  "critic": _n(_CRITIC, 740, 190), "reviser": _n(_REVISER, 740, 330, what="One fix at most (max_fixes), and it "
                                                              "must keep the brief's must-say points."),
                  "reply": _n(_REPLY, 940, 70)},
        "edges": [("evidence", "researcher", "", 0), ("researcher", "writer", "brief", 0), ("writer", "critic", "draft", 0),
                  ("critic", "reply", "pass", 0), ("critic", "reviser", "fail", -40), ("reviser", "critic", "re-grade", -40)],
    },
    "expert_ensemble": {
        "nodes": {"evidence": _EV,
                  "expert.policy": ("policy expert", "llm", 320, 70, "Assesses the case strictly by the policy clauses: what is "
                                    "allowed, the conditions, the deadlines."),
                  "expert.logistics": ("logistics expert", "llm", 320, 190, "Assesses delivery facts: dates, delays, the parcel's "
                                       "status, what happens next."),
                  "expert.care": ("customer-care expert", "llm", 320, 310, "Assesses tone and next steps: what the customer "
                                  "needs to hear and do."),
                  "aggregator": ("aggregator", "llm", 560, 190, "Writes ONE reply that covers every expert's must-include points "
                                 "and avoids their risks."),
                  "critic": _n(_CRITIC, 770, 190), "reviser": _n(_REVISER, 770, 330),
                  "reply": _n(_REPLY, 950, 70)},
        "edges": [("evidence", "expert.policy", "", 0), ("evidence", "expert.logistics", "parallel", 0), ("evidence", "expert.care", "", 0),
                  ("expert.policy", "aggregator", "", 0), ("expert.logistics", "aggregator", "", 0), ("expert.care", "aggregator", "", 0),
                  ("aggregator", "critic", "draft", 0), ("critic", "reply", "pass", 0), ("critic", "reviser", "fail", -40),
                  ("reviser", "critic", "re-grade", -40)],
    },
    "debate": {
        "nodes": {"evidence": _EV,
                  "advocate": ("customer advocate", "llm", 330, 80, "Argues for the most helpful answer the evidence allows."),
                  "guardian": ("policy guardian", "llm", 330, 300, "Argues for the most exact answer: nothing promised that the "
                               "policy does not allow."),
                  "judge-writer": ("judge-writer", "llm", 570, 190, "Reads both final positions and writes the reply both sides "
                                   "can accept: everything the guardian requires, every option the advocate shows is allowed."),
                  "critic": _n(_CRITIC, 780, 190), "reviser": _n(_REVISER, 780, 330),
                  "reply": _n(_REPLY, 950, 70)},
        "edges": [("evidence", "advocate", "", 0), ("evidence", "guardian", "", 0), ("advocate", "guardian", "rebut", 45),
                  ("guardian", "advocate", "rebut", 45), ("advocate", "judge-writer", "", 0), ("guardian", "judge-writer", "", 0),
                  ("judge-writer", "critic", "draft", 0), ("critic", "reply", "pass", 0), ("critic", "reviser", "fail", -40),
                  ("reviser", "critic", "re-grade", -40)],
    },
    "graph_of_thoughts": {
        "nodes": {"evidence": _EV,
                  "generate": ("generate thoughts", "llm", 290, 190, "Generates k candidate thoughts, each from a different angle "
                               "(the decision, conditions, alternatives, next step, what NOT to say), with evidence ids."),
                  "score + merge": ("score + merge", "llm", 490, 190, "Scores every thought (supported? relevant?), merges "
                                    "duplicates into new nodes (M1…) and orders the kept nodes: the graph."),
                  "aggregate": ("aggregate", "llm", 690, 190, "Writes the reply by walking the kept nodes in order."),
                  "critic": _n(_CRITIC, 870, 190), "reviser": _n(_REVISER, 870, 330),
                  "reply": _n(_REPLY, 870, 60)},
        "edges": [("evidence", "generate", "", 0), ("generate", "score + merge", "k thoughts", 0),
                  ("score + merge", "aggregate", "ordered graph", 0), ("aggregate", "critic", "draft", 0),
                  ("critic", "reply", "pass", 0), ("critic", "reviser", "fail", -40), ("reviser", "critic", "re-grade", -40)],
    },
    "reflexion": {
        "nodes": {"memory": ("lesson memory", "memory", 90, 60, "Lessons written after earlier failures, stored per intent and "
                             "decision (pattern_memory, kind = lesson)."),
                  "evidence": _n(_EV, 90, 250),
                  "recall": ("recall lessons", "memory", 300, 60, "Loads up to max_lessons lessons for this intent and decision."),
                  "writer": ("writer", "llm", 330, 250, "Drafts the reply with the lessons as guidance."),
                  "critic": _n(_CRITIC, 560, 250),
                  "reflect": ("reflect", "llm", 560, 60, "After a failure: writes a lesson (what went wrong, what to do next "
                              "time) and saves it to memory."),
                  "reviser": _n(_REVISER, 780, 60, what="Revises once, with the new lesson added to the grader's issues."),
                  "reply": _n(_REPLY, 860, 250)},
        "edges": [("memory", "recall", "", 0), ("recall", "writer", "lessons", 0), ("evidence", "writer", "", 0),
                  ("writer", "critic", "draft", 0), ("critic", "reply", "pass", 0), ("critic", "reflect", "fail", 0),
                  ("reflect", "memory", "save lesson", -60), ("reflect", "reviser", "", 0), ("reviser", "critic", "re-grade", 0)],
    },
    "voyager": {
        "nodes": {"memory": ("skill library", "memory", 90, 60, "Skills that passed every check: a template with <placeholders> "
                             "and a checklist, stored per intent and decision (kind = skill). Ranked by successes."),
                  "evidence": _n(_EV, 90, 250),
                  "retrieve skill": ("retrieve skill", "memory", 310, 60, "Takes the best skill for this intent and decision, "
                                     "or explores without one (the curriculum)."),
                  "writer": ("writer", "llm", 330, 250, "Applies the skill: fills every placeholder from the evidence only."),
                  "critic": _n(_CRITIC, 560, 250), "reviser": _n(_REVISER, 560, 380),
                  "add skill": ("abstract new skill", "llm", 600, 60, "When a reply passed and no skill existed: turns it into "
                                "a reusable template + checklist and adds it to the library."),
                  "reply": _n(_REPLY, 860, 250)},
        "edges": [("memory", "retrieve skill", "", 0), ("retrieve skill", "writer", "best skill", 0), ("evidence", "writer", "", 0),
                  ("writer", "critic", "draft", 0), ("critic", "reply", "pass", 0), ("critic", "reviser", "fail", -40),
                  ("reviser", "critic", "re-grade", -40), ("critic", "add skill", "pass, new", 0), ("add skill", "memory", "add", -60)],
    },
    "skill_builder": {
        "nodes": {"memory": ("SOP library", "memory", 90, 60, "Procedural skills: a named SOP with steps and pitfalls per intent "
                             "and decision (kind = sop)."),
                  "evidence": _n(_EV, 90, 250),
                  "load SOP": ("load SOP", "memory", 320, 60, "Uses the stored SOP for this intent and decision when there is one."),
                  "build SOP": ("build SOP", "llm", 320, 160, "No SOP yet: builds one from the policy clauses and saves it."),
                  "writer": ("writer", "llm", 560, 250, "Drafts the reply by following the SOP's steps and avoiding its pitfalls."),
                  "critic": _n(_CRITIC, 760, 250), "reviser": _n(_REVISER, 760, 380),
                  "reply": _n(_REPLY, 940, 120)},
        "edges": [("memory", "load SOP", "", 0), ("load SOP", "writer", "steps", 0), ("evidence", "build SOP", "none yet", 0),
                  ("build SOP", "memory", "save", 40), ("build SOP", "writer", "steps", 0), ("evidence", "writer", "", 0),
                  ("writer", "critic", "draft", 0), ("critic", "reply", "pass", 0), ("critic", "reviser", "fail", -40),
                  ("reviser", "critic", "re-grade", -40)],
    },
}

# Prompts (kartify/prompts.py REGISTRY) and their schemas, per pattern.
PROMPTS = {
    "critique_loop": ["kartify-responder", "kartify-critic", "kartify-reviser"],
    "single_pass": ["kartify-responder", "kartify-critic"],
    "self_consistency": ["kartify-writer", "kartify-critic"],
    "researcher_writer_critic": ["kartify-researcher", "kartify-writer", "kartify-critic", "kartify-reviser"],
    "expert_ensemble": ["kartify-expert", "kartify-writer", "kartify-critic", "kartify-reviser"],
    "debate": ["kartify-debater", "kartify-writer", "kartify-critic", "kartify-reviser"],
    "graph_of_thoughts": ["kartify-thoughts", "kartify-thought-scorer", "kartify-writer", "kartify-critic", "kartify-reviser"],
    "reflexion": ["kartify-writer", "kartify-critic", "kartify-reflector", "kartify-reviser"],
    "voyager": ["kartify-writer", "kartify-critic", "kartify-skill-abstractor", "kartify-reviser"],
    "skill_builder": ["kartify-sop-builder", "kartify-writer", "kartify-critic", "kartify-reviser"],
}
SCHEMA_OF = {"kartify-responder": "RESPONDER_SCHEMA", "kartify-writer": "RESPONDER_SCHEMA", "kartify-critic": "CRITIC_SCHEMA",
             "kartify-reviser": "REVISER_SCHEMA", "kartify-researcher": "RESEARCH_SCHEMA", "kartify-expert": "EXPERT_SCHEMA",
             "kartify-debater": "DEBATE_SCHEMA", "kartify-thoughts": "THOUGHTS_SCHEMA",
             "kartify-thought-scorer": "THOUGHT_SCORE_SCHEMA", "kartify-reflector": "REFLECTION_SCHEMA",
             "kartify-skill-abstractor": "SKILL_SCHEMA", "kartify-sop-builder": "SOP_SCHEMA"}

# ── documentation ────────────────────────────────────────────────────────────────────────────────────────────────
DOCS: dict[str, dict] = {
    "critique_loop": {
        "tagline": "Draft, check every claim, fix what is wrong, stop when it passes or the budget runs out.",
        "origin": "Self-Refine (Madaan et al., 2023) and Chain-of-Verification (Dhuliawala et al., 2023): a model improves its "
                  "own output with feedback, and checks claims one by one instead of judging the whole answer at once.",
        "intuition": "A careful support agent writes a reply, reads it back line by line against the order screen and the "
                     "policy, and corrects anything that does not match. The loop is bounded, so a hard case cannot spin "
                     "forever, and the best draft is kept if none is perfect.",
        "steps": ["The responder writes a draft from the evidence pack and cites evidence ids (F1, D1, RR-3…).",
                  "The code verifier checks the facts code can check: amounts, dates, order ids, citations that exist.",
                  "The LLM critic splits the draft into claims and marks each supported or not, then scores groundedness, "
                  "precision and completeness and checks the policy.",
                  "If anything failed, the reviser rewrites the draft to fix exactly those issues, and it is graded again.",
                  "This repeats up to max_revisions times; the first passing draft wins, otherwise the best-scoring one."],
        "strengths": ["Catches its own mistakes before the customer sees them.",
                      "Cost adapts to difficulty: easy questions pass first time (2 calls), hard ones get more.",
                      "Every revision has a written reason (the grader's issues), which is easy to audit."],
        "weaknesses": ["The same model family grades and writes, so shared blind spots survive.",
                       "Each revision adds a full critic call: latency grows on hard cases.",
                       "A critic that is too strict causes needless revisions."],
        "use_when": ["Every claim must be right (money, dates, policy).", "You need an audit trail of what was fixed and why."],
        "avoid_when": ["Latency budget is very tight.", "The grader is unreliable for the domain (it will revise good answers)."],
        "knobs": [("max_revisions", "How many fix-and-regrade rounds are allowed (0-3). Optuna searches this.")],
        "tips": ["Put code checks first: they are free and never hallucinate.",
                 "Keep the best draft, not the last one: a revision can make things worse.",
                 "Log the issues per revision; they are your best source of prompt fixes."],
        "exercises": ["Find a run where the first draft failed. Which issue did the reviser fix, and did the score go up?",
                      "Set max_revisions to 0 in Admin and compare its pass rate with single pass."],
    },
    "single_pass": {
        "tagline": "One draft, graded once. The baseline every other pattern has to beat.",
        "origin": "Zero-shot generation with structured output: the simplest agent step. In experiments it is the control arm.",
        "intuition": "If one good prompt and a clean evidence pack already give a correct reply, every extra model call is "
                     "cost without benefit. Single pass tells you how good 'just ask once' is, so the other patterns have to "
                     "earn their extra calls.",
        "steps": ["The responder writes one draft from the evidence pack.",
                  "The same critic and code verifier grade it once, so it is measured exactly like every other pattern.",
                  "The draft goes to the guard whether it passed or not: nothing is revised."],
        "strengths": ["Fastest and cheapest (2 calls, one of them only to measure).", "Easy to reason about and to debug.",
                      "The natural control arm for A/B tests."],
        "weaknesses": ["No recovery from a wrong first draft.", "Quality depends entirely on the prompt and the evidence."],
        "use_when": ["Simple, factual questions (order status).", "As the control in an experiment."],
        "avoid_when": ["Answers combine several policy conditions.", "A wrong answer is expensive."],
        "knobs": [],
        "tips": ["Run it next to your real pattern in shadow mode: if it passes just as often, you are overpaying.",
                 "In production you could skip the grading call; here it stays so the numbers are comparable."],
        "exercises": ["Which questions does single pass fail that the critique loop passes? What do they have in common?"],
    },
    "self_consistency": {
        "tagline": "Write several drafts from different angles, grade them all, keep the best, and measure how much they agree.",
        "origin": "Self-Consistency (Wang et al., 2022) samples several reasoning paths and takes the majority answer. Free "
                  "text has no single answer to vote on, so here the paths are graded by the verifier and the best one wins "
                  "(best-of-N), and their agreement is reported.",
        "intuition": "Ask three colleagues to answer the same ticket in different styles and send the one that is checked as "
                     "correct. If all three say the same thing, you can be confident; if they disagree, the case is harder "
                     "than it looks.",
        "steps": ["N writers draft in parallel, each with a different angle (outcome first, next step first, shortest…).",
                  "Each draft is graded by the critic and the code verifier (also in parallel).",
                  "Code picks the passing draft with the highest score and computes the drafts' agreement."],
        "strengths": ["Robust against an unlucky first draft.", "Agreement is a free uncertainty signal.",
                      "Parallel: latency is close to one draft plus one grade."],
        "weaknesses": ["Cost grows with N (2N calls).", "If every path shares the same misunderstanding, voting cannot fix it."],
        "use_when": ["Important replies where variance between drafts is a real risk.", "You want a confidence signal."],
        "avoid_when": ["Cost matters more than the last few points of quality.", "Simple questions with one obvious answer."],
        "knobs": [("n", "Number of paths (2-5). Optuna searches 2-4.")],
        "tips": ["Low agreement is a good trigger for human review.", "Different angles beat different temperatures for text."],
        "exercises": ["Find a run where the paths disagreed. Which angle won, and why did the others fail?"],
    },
    "researcher_writer_critic": {
        "tagline": "Separate thinking about what to say from writing it: a brief first, then the draft, then one fix.",
        "origin": "Role-specialised pipelines (for example STORM, Shao et al., 2024, which researches before writing) and "
                  "the planner-writer-reviewer teams common in multi-agent frameworks.",
        "intuition": "A good writer works from a brief. The researcher decides the customer's real need, the key points with "
                     "their sources, what must be said and what to avoid; the writer only has to say it well.",
        "steps": ["The researcher reads the evidence and writes a brief (need, key points with evidence ids, must-say, avoid).",
                  "The writer drafts from the brief and the evidence.",
                  "The critic grades it; if it fails, the reviser makes at most max_fixes fixes and must keep the must-say points."],
        "strengths": ["The right points in the right order on long or tricky answers.",
                      "The brief is a readable plan you can inspect when an answer goes wrong."],
        "weaknesses": ["One more call than the critique loop's best case.", "A wrong brief misleads the writer confidently."],
        "use_when": ["Answers with several parts or conditions.", "You want to review the plan, not only the text."],
        "avoid_when": ["Short factual answers: the brief is overhead."],
        "knobs": [("max_fixes", "Fix rounds after the first grade (0-2).")],
        "tips": ["Ask the researcher for 'avoid' items: they stop the writer from over-promising."],
        "exercises": ["Compare a brief with the final reply. Did every must-say point make it in?"],
    },
    "expert_ensemble": {
        "tagline": "Policy, logistics and customer-care experts assess the case in parallel; an aggregator writes one reply.",
        "origin": "Mixture-of-Agents (Wang et al., 2024) and classic ensembles of specialists: several narrow views are "
                  "combined by an aggregator.",
        "intuition": "A complicated ticket (late, damaged and asking for a refund) touches several teams. Ask each team what "
                     "the reply must include and what it must not risk, then write one answer that satisfies all of them.",
        "steps": ["Three experts assess the case in parallel, each with its own focus, confidence, must-include points and risks.",
                  "The aggregator writes one reply that covers every must-include point and avoids the risks.",
                  "The critic grades it; one revision if it fails."],
        "strengths": ["Covers cases that cut across areas.", "Parallel experts keep latency reasonable.",
                      "Each expert's view is inspectable."],
        "weaknesses": ["5 calls even for easy questions.", "The aggregator can produce long replies trying to please everyone."],
        "use_when": ["Multi-issue cases.", "Different stakeholders each have hard requirements."],
        "avoid_when": ["Single-issue questions.", "Tight cost budgets."],
        "knobs": [],
        "tips": ["Give each expert a narrow focus; overlapping experts only add cost."],
        "exercises": ["Which expert's must-include points were dropped by the aggregator in a failing run?"],
    },
    "debate": {
        "tagline": "A customer advocate and a policy guardian argue; a judge writes the reply both can accept.",
        "origin": "Multi-agent debate (Du et al., 2023; Liang et al., 2023): models that argue and rebut each other correct "
                  "more errors than one model reflecting alone.",
        "intuition": "Support has two pulls: be as helpful as possible, and never promise what the policy does not allow. "
                     "Making each pull an explicit voice, and letting them rebut each other, surfaces the trade-off "
                     "instead of hiding it in one prompt.",
        "steps": ["The advocate and the guardian each state a position with arguments (in parallel).",
                  "In each rebuttal round they read the other's position, rebut what is wrong and concede what is right.",
                  "The judge-writer writes the reply from both final positions; the critic grades it, one revision if needed."],
        "strengths": ["Good on borderline cases: what can be offered versus what must not be promised.",
                      "Concessions show exactly where the two sides agree."],
        "weaknesses": ["Slow and expensive (4-6 calls).", "Debaters can agree on a shared mistake."],
        "use_when": ["Borderline policy cases, goodwill gestures, exceptions."],
        "avoid_when": ["Clear-cut cases where both sides would say the same thing."],
        "knobs": [("rounds", "Rebuttal rounds after the opening statements (1-2).")],
        "tips": ["Read the concessions: they are the safest content for the reply."],
        "exercises": ["Find a run where the guardian stopped the advocate from promising something. What was it?"],
    },
    "graph_of_thoughts": {
        "tagline": "Generate thoughts, score and merge them into a graph, then write the reply by walking the graph.",
        "origin": "Graph of Thoughts (Besta et al., 2023): thoughts are nodes that can be scored, merged and combined, "
                  "not only extended in a chain or a tree.",
        "intuition": "Before answering, jot down everything that might matter from different angles, cross out what the "
                     "evidence does not support, merge what overlaps, put the rest in order, and only then write.",
        "steps": ["Generate k thoughts from different angles (the decision, conditions, alternatives, next step, what NOT "
                  "to say), each with evidence ids.",
                  "The scorer marks each thought supported and relevant or not, merges duplicates into new nodes (M1…) and "
                  "orders the kept nodes.",
                  "The aggregator writes the reply from the ordered nodes; the critic grades it, one refinement if it fails."],
        "strengths": ["Multi-part answers come out complete and well ordered.",
                      "Unsupported thoughts are dropped before they reach the reply.",
                      "The thought graph is a readable explanation of the answer."],
        "weaknesses": ["4-5 calls, slower than linear patterns.", "A 'what NOT to say' thought can leak into the reply."],
        "use_when": ["Questions whose answer combines several conditions."],
        "avoid_when": ["One-fact questions."],
        "knobs": [("k", "Number of thoughts to generate (3-7). Optuna searches 3-6.")],
        "tips": ["Keep the merge step: it is what makes this a graph rather than a list."],
        "exercises": ["Open a replay's thought graph. Which thoughts were dropped, and was the scorer right?"],
    },
    "reflexion": {
        "tagline": "Learn from failures: write a lesson when a draft fails, and give past lessons to the next writer.",
        "origin": "Reflexion (Shinn et al., 2023): agents improve through verbal self-reflection stored in an episodic "
                  "memory, without changing model weights.",
        "intuition": "A new agent makes a mistake, the team lead explains it, and the agent writes it on a sticky note for "
                     "next time. Here the note is stored per kind of question and decision and handed to the writer.",
        "steps": ["Recall up to max_lessons lessons for this intent and decision.",
                  "The writer drafts with the lessons as guidance; the critic grades it.",
                  "If it failed: the reflector writes a new lesson from the issues, saves it, and the draft is revised once with it."],
        "strengths": ["Stops repeating the same mistake.", "Learning is plain text you can read, edit or delete.",
                      "Cheap when it works: 2 calls."],
        "weaknesses": ["A bad lesson is also remembered.", "Lessons only help questions of the same intent and decision.",
                       "Nothing to learn from until something fails."],
        "use_when": ["Recurring questions with recurring mistakes."],
        "avoid_when": ["Every question is different.", "You cannot review what the agent learns."],
        "knobs": [("max_lessons", "How many lessons the writer gets (default 3)."),
                  ("learning_enabled", "Admin switch: off means lessons are used but not written.")],
        "tips": ["Review lessons like code: they change behaviour.", "Compare cold and warm runs to see whether lessons help."],
        "exercises": ["Read the lessons in the memory section. Would you keep all of them?",
                      "Compare a cold and a warm run of the same question."],
    },
    "voyager": {
        "tagline": "Turn replies that passed every check into reusable skills, and apply the best skill next time.",
        "origin": "Voyager (Wang et al., 2023): a lifelong-learning agent with a skill library of verified programs and an "
                  "automatic curriculum. Here a skill is a reply template with a checklist instead of code.",
        "intuition": "When a reply is checked and correct, save it as a template for that kind of case. Next time, start from "
                     "the template and fill it in from the new evidence. New kinds of cases add new skills.",
        "steps": ["Retrieve the best skill for this intent and decision (ranked by successes), or explore without one.",
                  "The writer applies the skill, filling every placeholder from the evidence only; the critic grades it.",
                  "If the reply passed and no skill existed, it is abstracted into a new skill and added to the library."],
        "strengths": ["Gets cheaper and more consistent as the library grows.", "Skills are readable and editable.",
                      "Success counts show which skills work."],
        "weaknesses": ["A template can carry over details that do not apply.", "Cold start: the first answers explore."],
        "use_when": ["High-volume, repeating questions."],
        "avoid_when": ["Rare one-off cases.", "Facts change often and templates go stale."],
        "knobs": [("learning_enabled", "Admin switch: off means skills are used but none are added.")],
        "tips": ["Skills must use placeholders, never the old order's facts.", "Retire skills whose success rate drops."],
        "exercises": ["Compare a cold run (no skill) with a warm run (skill applied) for the same question."],
    },
    "skill_builder": {
        "tagline": "Before answering, build or load a step-by-step procedure (SOP) for this kind of case, then follow it.",
        "origin": "Procedural memory for agents, such as Agent Workflow Memory (Wang et al., 2024), which induces reusable "
                  "workflows from experience; here the procedure is built from the policy before the first answer.",
        "intuition": "Support teams write SOPs: for a lost parcel, do these steps, avoid these pitfalls. The agent writes "
                     "its own SOP from the policy the first time it meets a kind of case and follows it every time after.",
        "steps": ["Load the SOP for this intent and decision, or build one from the policy clauses and save it.",
                  "The writer follows the SOP's steps and avoids its pitfalls; the critic grades it, one revision if needed."],
        "strengths": ["Consistent handling of each kind of case.", "The SOP is a readable, reviewable procedure.",
                      "After the first build it costs the same as a simple draft."],
        "weaknesses": ["An SOP built from one case may not fit the next.", "The first answer per case type is slower."],
        "use_when": ["You want standardised handling and readable procedures."],
        "avoid_when": ["Policies change often (SOPs need rebuilding)."],
        "knobs": [("learning_enabled", "Admin switch: off means an SOP is built for each answer but not saved.")],
        "tips": ["Review new SOPs before trusting them in production."],
        "exercises": ["Read an SOP in the memory section. Is any step not backed by a policy clause?"],
    },
}
