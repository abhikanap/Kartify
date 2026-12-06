"""🧑‍💼 Support desk: the human side of human-in-the-loop - approve refunds above the limit, work escalated cases."""
from __future__ import annotations

import streamlit as st

from kartify import config as C, store
from ui.common import chip, esc, page_header, sidebar_status

PRIO = {"urgent": "red", "high": "red", "normal": "blue", "low": "green"}


def page():
    page_header("Support Desk", "Human-in-the-loop · refund approvals (RR-11) · escalated cases with AI hand-over summaries")
    sidebar_status()
    req = store.list_table("return_requests")
    tix = store.list_table("support_tickets")
    pending = req[req["status"] == "pending_review"] if not req.empty else req
    open_t = tix[tix["status"] == "open"] if not tix.empty else tix
    a, b, c, d = st.columns(4)
    a.metric("Approvals waiting", len(pending))
    b.metric("Open cases", len(open_t))
    c.metric("Requests (all)", len(req))
    d.metric("Auto-approve limit", f"${C.AUTO_APPROVE_LIMIT:.0f}")
    reviewer = st.text_input("Reviewer name", value="specialist-1")

    st.markdown("### 💰 Refunds waiting for approval")
    if pending.empty:
        st.caption("Nothing to approve. Refunds above the limit created by the agent appear here.")
    for _, r in pending.iterrows():
        with st.container(border=True):
            st.markdown(f"**{r['request_id']}** · {r['customer_id']} · {r['order_id']} · {chip(r['kind'])}"
                        f"{chip('$%.2f' % r['refund_amount'], 'blue')}{chip('clauses ' + r['clauses'], 'violet')}",
                        unsafe_allow_html=True)
            order = store.fetch_order(r["order_id"], r["customer_id"])
            if order:
                st.caption(f"{order['product_description']} · paid ${order['price_paid']:.2f} · delivered {order['actual_delivery'] or '—'}"
                           f" · condition: {order['return_conditions']}")
            note = st.text_input("Note", key=f"n-{r['request_id']}", placeholder="optional")
            x, y, _ = st.columns([1, 1, 4])
            if x.button("✅ Approve", key=f"a-{r['request_id']}", type="primary"):
                store.decide_request(r["request_id"], True, reviewer, note)
                st.rerun()
            if y.button("✖ Reject", key=f"r-{r['request_id']}"):
                store.decide_request(r["request_id"], False, reviewer, note)
                st.rerun()

    st.markdown("### 🎫 Escalated cases")
    if open_t.empty:
        st.caption("No open cases. Lost parcels, payment disputes, angry customers and guardrail blocks create cases here.")
    for _, t in open_t.iterrows():
        with st.container(border=True):
            st.markdown(f"**{t['ticket_id']}** · {t['customer_id']} · {t['order_id']} · {chip(t['category'])}"
                        f"{chip(t['priority'], PRIO.get(t['priority'], ''))}", unsafe_allow_html=True)
            st.markdown(f"**AI hand-over summary:** {esc(t['summary'])}")
            st.markdown(f"**Suggested next step:** {esc(t['suggested_next_step'])}")
            with st.expander("Conversation"):
                st.text(t["transcript"])
            if st.button("Close case", key=f"c-{t['ticket_id']}"):
                store.close_ticket(t["ticket_id"])
                st.rerun()

    with st.expander("All return / replacement / warranty requests"):
        st.dataframe(req, hide_index=True, width="stretch")
    with st.expander("All cases"):
        st.dataframe(tix, hide_index=True, width="stretch")
