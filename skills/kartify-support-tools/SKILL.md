---
name: kartify-support-tools
description: Answer questions about a Kartify order, return, refund, replacement or warranty with the Kartify MCP tools and cite the policy clauses. Use when someone asks about a Kartify order or what Kartify's policy allows.
---

# Kartify support tools

Use the Kartify MCP server (`/mcp` on the running app). Its tools only read; they cannot create a return or a refund.

1. Ask for the customer ID and the order ID if you do not have both. Orders are only returned to their owner.
2. Call `get_order_facts`. The dates and day counts are already worked out: do not recalculate them.
3. For a return, refund, replacement, warranty, cancellation, delivery or payment question, call `check_eligibility`.
   The decision is made in code. Explain it; never overrule it.
4. For a general policy question, call `search_policy`.
5. Reply briefly. Cite the clause IDs you used, such as `RR-3`. Say what happens next.

Never ask for card numbers, bank details or one-time passcodes. Never promise an earlier delivery date.
