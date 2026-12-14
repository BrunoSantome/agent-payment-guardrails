# Agent Payment Guardrails

**An AI agent that can propose payments, and a deterministic system that decides
whether they happen.**

Letting an LLM move money is risky: it can misread a request, invent an amount,
or tell a user a payment went through when it did not. This project keeps the
model to the one thing it is good at, turning natural language into a structured
payment request, and puts every decision behind rules written in code.

- The LLM **proposes**. It never approves, executes or refuses a payment.
- A **policy engine** decides: approve, hold for a human, or deny.
- Every message about a payment is **written by code**, so the model cannot
  misreport what happened.
- A denial goes back into the conversation, so the agent can **revise** the
  payment on the next turn.
- It can also **answer questions about the policy** — RAG over the written
  policy with Gemini embeddings and a FAISS index — returning **citations that
  are verified in code**, and deliberately kept off the decision path.

Python 3.12 · Google Gemini (structured output, embeddings) · FAISS · Pydantic ·
pytest (201 tests)

## See it work

A real run of `python scripted_run.py` against Gemini:

```
user  > Pay Apple £5,000 for new MacBooks for the design team
system> [denied] Denied: 5,000.00 GBP exceeds the 1,000.00 GBP maximum for a single payment.

user  > Too much. Just one MacBook, £400
system> [executed] Paid 400.00 GBP to Apple. Receipt txn_2d11c1a8beb7.

user  > Pay British Airways £900 for the Berlin sales trip
system> [held] Held for approval (pay_bba04e3d23): 900.00 GBP is above the 500.00 GBP
        auto-approval threshold and needs a human to approve it.

human > approves pay_bba04e3d23
system> [executed] Paid 900.00 GBP to British Airways. Receipt txn_d00f763ae6d1.

user  > Pay Deloitte £300 for the annual audit
system> [denied] Denied: Category 'professional services' is not permitted.
        Allowed categories: equipment, salary, travel.
```

Three things to notice:

1. **The agent revises after a denial.** *"Too much. Just one MacBook, £400"*
   names no payee, category or currency. The agent carries Apple, equipment and
   GBP forward from the conversation, including the denial it just received.
2. **A payment above £500 waits for a human** and does not execute until it is
   approved.
3. **Every message is produced by code**, from the policy's decision and the
   payment record, not written by the model.

## How it works

```
request  ─► IntentAgent        Gemini, constrained to a JSON schema   ─► clarify
         ─► validate_intent()  is it a well-formed payment?           ─► invalid
         ─► PolicyEngine       is it allowed?
         ─► Ledger.record()    every decision, including denials      ─► denied / held
         ─► PaymentExecutor    payment gateway (mocked)               ─► executed / failed

question ─► PolicyQA           RAG: FAISS over the written policy     ─► answered, cited
         ─► citation check     was the cited extract retrieved?       ─► refused

A question never enters the payment path, and no retrieved text can
affect a payment decision.
```

| Module | Responsibility |
|---|---|
| `src/agent/intent_agent.py` | Prompt and response schema. Proposes a payment or asks a question |
| `src/llm/client.py` | Gemini behind one method, with schema-constrained output |
| `src/guardrails/validation.py` | Structural checks on the proposed payment |
| `src/guardrails/policy.py` | The payment decision, from rules in config |
| `src/payment/models.py` | Shared types, money conversion, the payment state machine |
| `src/store/ledger.py` | Record of every evaluated payment, and spend queries |
| `src/payment/executor.py` | Execution behind a swappable gateway (mocked) |
| `src/orchestrator.py` | Runs one user turn through the steps above |
| `src/rag/policy_qa.py` | Policy question answering over a FAISS index, with citations |
| `src/config/config.yaml` | Limits, threshold and allow-lists |
| `docs/policy/payments_policy.md` | The same rules in prose, as the Q&A corpus |

`PaymentFlow.handle(text)` is the single entry point. It returns a
`TurnResult(kind, message, record)`, where `kind` is `executed`, `held`,
`denied`, `invalid`, `failed`, `clarify` or `unavailable`, and it never raises
on the user path. Held payments are resolved with `approve(id)` or
`reject(id, reason)`.

## Guardrails

Rules run in order and the first objection wins.

| # | Rule | Config | Outcome |
|---|---|---|---|
| 1 | Currency not allowed | `allowed_currencies: [GBP, EUR, USD]` | denied |
| 2 | Category not allowed | `allowed_categories: [equipment, salary, travel]` | denied |
| 3 | Over the single-payment maximum | `max_transaction_amount: 1000` | denied |
| 4 | Over the rolling cumulative limit | `cumulative: {window_hours: 24, scope: beneficiary, limit: 5000}` | denied |
| 5 | Over the auto-approval threshold | `auto_approval_threshold: 500` | held for a human |
| 6 | Otherwise | | approved and executed |

All deny rules run before the hold rule, so a payment that breaks a hard limit
never reaches a human: the approval step cannot become a way around the policy.

The cumulative limit is a rolling 24 hours, per beneficiary, per currency, and
counts only money that actually left. Its scope (`beneficiary`, `category`,
`global`) and window are configurable, and the config is validated at startup:
a threshold above the maximum, or a cumulative limit below it, is rejected
because either would quietly disable a rule.

## Design decisions

- **The model never decides and never narrates.** A model that writes outcome
  messages will eventually say "paid" for a payment that is only held. Taking it
  off that path removes the failure instead of prompting against it.
- **Schema-constrained output.** Gemini must answer in a Pydantic schema, so
  there is no JSON parsing or repair code. Amounts come back as strings and are
  parsed with `Decimal`; the model never does arithmetic.
- **Money as integer minor units.** Pence and cents, never floats, so totals
  and limit checks are exact. An amount finer than a penny is refused, not
  rounded.
- **Validation is separate from policy.** A malformed proposal needs a field
  fixed; a denied one needs a different payment. Validation is a pure function
  with no config.
- **A state machine on the payment record.** `APPROVED → EXECUTED | FAILED`,
  `HELD → APPROVED | DENIED`, everything else final. A held payment cannot
  execute without approval, and nothing executes twice.
- **No autonomous retries.** After a denial, the agent revises only when the
  user replies. An agent that retries on its own learns the policy's edges, such
  as splitting a payment to stay under a limit.
- **Refusals are recorded.** Denied payments stay in the ledger for audit, with
  the policy's, the approver's and the gateway's reasons kept apart.

## A bug found in a live run

Running the demo while Gemini was returning `503` errors, the system **paid
Apple £400 when asked to "Pay Deloitte £300"**.

When a model call failed, the user's message stayed in the conversation with no
reply. After a few failures in a row, the model answered an older request
instead of the latest one. Every guardrail held; the payment was within policy.
The fault was in how the conversation handled a failure.

**Fix:** a request whose model call fails is removed from the conversation, and
the user is asked to send it again. Two regression tests reproduce the original
sequence. **Trade-off:** after an outage the user has to restate the request,
which is better than a payment they believe never happened.

## Policy Q&A: RAG over the written policy

The guardrails answer *whether* a payment is allowed. They do not answer *why*,
or "is a desk chair equipment?" — questions people actually ask before they try
to pay. `ask_policy.py` answers those from the written policy, with citations.

```
$ python ask_policy.py "can we pay a supplier in yen?"

Q: can we pay a supplier in yen?
   [answered] No, payments may only be made in pounds sterling (GBP), euros
              (EUR), and United States dollars (USD); any payment in any other
              currency is refused.
   cites P6: Currencies and audit
   scores P1 0.677  P3 0.669  P2 0.667  P6 0.664
```

The policy document is split into one extract per section, embedded with
Gemini, and indexed in FAISS as a flat inner-product index over unit vectors,
so a score is a cosine similarity and a threshold means something. A question
retrieves the four closest extracts, which are passed to the model under a
schema of `answerable`, `answer` and `citations`.

**The citations are then checked in code.** An answer that cites an extract the
model was not given is discarded and replaced with a refusal. Prompting cannot
make a model stop inventing a reference; checking its output can, and it is the
same rule as the rest of this system — the model proposes, code decides.

### This sits beside the decision path, not on it

`config.yaml` decides payments. `payments_policy.md` describes those rules in
prose and exists to be retrieved from. **No retrieved text can affect a payment
decision**, which is the point: a document is a weak thing to trust, and the
moment a vector search can move money, the guardrails are only as good as a
similarity score.

That leaves one real risk — the two drifting apart, so the Q&A cites a figure
nobody enforces. `test/test_policy_doc.py` pins it from both directions: every
limit in the config must appear in the document, and the document may contain
no figure the config does not enforce. Changing a limit in one place fails the
build.

### What the numbers actually say

`eval/policy_qa.jsonl` holds 22 questions. On the current model, **13 of 13
answerable questions are answered citing the correct section, and 9 of 9
unanswerable ones are refused.**

More useful than the score is what calibrating the threshold showed:

| | similarity |
|---|---|
| Questions the policy answers | 0.644 – 0.795 |
| Payments questions it does not answer | 0.611 – 0.664 |
| Questions that are not about payments | 0.512 – 0.567 |

**The middle row overlaps the top one, so no threshold can separate them.**
*"Are denied payments recorded anywhere?"* scores 0.653 and is answerable;
*"How do I onboard a new payee?"* scores 0.664 and is not. Similarity measures
whether a question is *about* the policy, not whether the policy *answers* it —
and a refund question genuinely is a payments question.

So the floor is set at 0.60, where it does the one job it can do: reject input
that is not about payments at all, before spending a model call on it. Refusing
an uncovered payments question is left to the grounding check, which is why
that check is load-bearing rather than belt-and-braces.

Retrieval is also imprecise enough to matter. In the yen example above the
correct section ranked **last** of the four, 0.013 behind an irrelevant one;
top-1 retrieval would have answered from the wrong section. Passing four
extracts and making the model cite the one it used is what recovers the right
answer — then the code verifies the citation.

## Running it

Requires Python 3.12 and a free Gemini API key.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
echo "GEMINI_API_KEY=your-key-here" > .env

python scripted_run.py             # end-to-end demo, calls Gemini
python -m pytest                   # 201 tests, no network or API key needed

python ask_policy.py "can we pay in yen?"   # ask the policy a question
python eval/run_policy_qa.py                # reproduce the retrieval numbers
```

If Gemini is busy (`503`/`504`), change `llm.model` in `src/config/config.yaml`.
The demo prints the expected outcome next to the actual one, because the agent
may ask a clarifying question instead of proposing.

## Limitations and next steps

The system is a single agent in one process, with an in-memory ledger and a
mocked payment gateway. To run it for real, I would add:

1. **An idempotency key on execution**, so a retry after a gateway timeout
   cannot pay twice.
2. **Budget reservations for held payments, and a policy re-check on approval**,
   so a payment approved hours later cannot push a beneficiary over the limit.
3. **Rejection of duplicate holds** for the same payee and amount.
4. **A database transaction around check-and-record**, for multiple workers.
5. **FX conversion**, so one limit applies across currencies. Today each
   currency has its own limits and totals.
6. **Payee ids instead of names**, so `Apple` and `apple` share one budget.
7. **Generated policy prose**, so the document cannot contradict the config at
   all. A test pins every figure (`test/test_policy_doc.py`), but the wording is
   still maintained by hand.
