"""📚 Policy library: the documents, the retriever (try a query, compare versions) and the refund-engine playground."""
from __future__ import annotations

import re

import pandas as pd
import streamlit as st

from kartify import config as C, policy_rag, refund_engine, store
from ui.common import chip, esc, page_header, sidebar_status

DOCS = list(policy_rag.RETRIEVAL_FILES) + ["worked-examples.md"]


def page():
    page_header("Policy Library", "Original Kartify policies (CC BY 4.0) · clause-level BM25 retrieval · decisions in code")
    sidebar_status()
    t1, t2, t3, t4 = st.tabs(["🔎 Retrieval explorer", "⚖️ Refund engine playground", "📄 Documents", "📏 Retrieval eval"])

    with t1:
        q = st.text_input("Ask the policy retriever", "Can I return my speaker if I opened it?")
        c1, c2, c3 = st.columns(3)
        version = c1.selectbox("Retriever version", ["v2", "v1", "v0"], help="v0 plain BM25 · v1 synonyms · v2 synonyms added after the eval")
        intent = c2.selectbox("Intent prior", ["(none)", "return_request", "delivery_issue", "warranty", "payment_issue", "policy_question"])
        k = c3.slider("k", 1, 8, 4)
        hits = policy_rag.search(q, k=k, intent=None if intent == "(none)" else intent, version=version)
        st.caption("Expanded query terms: " + " ".join(policy_rag.expand(q, version)))
        for h in hits:
            st.markdown(f'<div class="k-card"><h4>{esc(h["id"])} · {esc(h["title"])}</h4>{chip(h["doc"], "blue")}'
                        f'{chip("BM25 " + str(h["score"]), "green")}<div>{esc(h["text"])}</div></div>', unsafe_allow_html=True)

    with t2:
        st.caption(f"The same function the agent calls. Store date {C.STORE_DATE:%d %B %Y}.")
        cust = st.selectbox("Customer", store.all_customers(), index=10)
        orders = store.customer_orders(cust)
        oid = st.selectbox("Order", orders["order_id"], format_func=lambda o: f"{o} · " + orders.set_index("order_id").loc[o, "product_description"])
        a, b, c = st.columns(3)
        req = a.selectbox("Request", ["return", "replacement", "warranty", "cancel", "delivery", "payment"])
        reason = b.selectbox("Reason", ["change_of_mind", "defective", "damaged", "wrong_item", "not_received", "charged", "unknown"])
        opened = c.selectbox("Item opened?", ["unknown", "no", "yes"])
        order = store.fetch_order(oid, cust)
        d = refund_engine.decide(order, req, reason, opened)
        st.markdown(f'<div class="k-card"><h4>{esc(d.outcome)}</h4>{chip("eligible" if d.eligible else "not eligible", "green" if d.eligible else "red")}'
                    + (chip(f"refund ${d.refund_amount:.2f}", "blue") if d.refund_amount is not None else "")
                    + (chip(f"fee ${d.restocking_fee:.2f}", "red") if d.restocking_fee else "")
                    + (chip("needs human approval", "red") if d.needs_approval else "")
                    + chip("action: " + d.proposed_action, "violet")
                    + f"<p>{esc(d.summary)}</p>" + "".join(chip(c) for c in d.clauses) + "</div>", unsafe_allow_html=True)
        if d.conditions:
            st.caption("Conditions: " + "; ".join(d.conditions))
        with st.expander("Order facts the agent would see"):
            st.dataframe(pd.DataFrame(store.order_facts(order))[["id", "text"]], hide_index=True, width="stretch")

    with t3:
        st.info("All policy documents are original works written for this course about a fictional company and are released "
                "under **CC BY 4.0**: free to use and adapt, including in commercial courses, with attribution.")
        pick = st.radio("Document", DOCS, horizontal=True)
        raw = (C.POLICY_DIR / pick).read_text(encoding="utf-8")
        st.markdown(re.sub(r"^---.*?---\s*", "", raw, flags=re.S))

    with t4:
        rows = []
        for v in ("v0", "v1", "v2"):
            r = policy_rag.evaluate(version=v)
            rows.append({"version": v, "hit@4": round(r["hit_rate_at_k"], 3), "MRR": round(r["mrr"], 3)})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.bar_chart(pd.DataFrame(rows).set_index("version")[["MRR"]])
        r = policy_rag.evaluate(version="v2")
        st.dataframe(pd.DataFrame(r["rows"]), hide_index=True, width="stretch")
        st.caption("Each miss in v1 became a synonym in v2 (stage 8: continuous improvement). `python -m kartify.cli retrieval-eval` "
                   "logs the comparison to MLflow.")
