# Kartify policy library

Five policy documents and one book of worked examples for **Kartify**, the fictional online retailer in the
GL-LLMOps Week-1 case study. The agent retrieves clauses from the five policies (`policy_rag.py`) and every
customer-facing statement about returns, refunds, delivery, warranty or payments must cite a clause ID
(`RR-3`, `SD-4`, ...). The refund engine (`refund_engine.py`) implements the same clauses in code.

| File | Clause prefix | Covers |
| --- | --- | --- |
| `returns-and-refunds.md` | RR | change-of-mind returns, conditions, refund amount, timing, approvals |
| `shipping-and-delivery.md` | SD | dispatch, expected dates, delays, lost parcels, refusing delivery |
| `warranty-and-replacement.md` | WR | defective / damaged / wrong items, warranty claims |
| `payments-and-cancellations.md` | PC | failed payments, cancellations, refund method |
| `support-escalation-and-privacy.md` | ES | when to hand over to a human, privacy, tone |
| `worked-examples.md` | EX | decisions on real orders from the course dataset (for people and tests, not retrieval) |

## Licence

These documents are **original works written for this course**. Kartify is a fictional company, and no text was
copied from any real retailer's policy. They are released under
**Creative Commons Attribution 4.0 International (CC BY 4.0)**: you may copy, adapt and use them, including in
commercial courses, as long as you give credit ("Kartify policy library, GL-LLMOps course materials, CC BY 4.0").
The rules are illustrative and are not legal advice.
