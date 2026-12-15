"""The state carried between graph nodes.

Everything here must survive a round trip through JSON, because the
checkpointer writes it to SQLite between turns - that is the whole point of
using a graph for this flow. So no `PaymentRecord`, no `Evaluation`, no
`PolicyReply`: ids, strings, numbers and plain dicts only. A node that needs a
record fetches it from the ledger by `record_id`.

This is the main difference from `PaymentFlow`, which passes objects around in
memory because it never has to put the conversation down and pick it up again.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class FlowState(TypedDict, total=False):
    # The new user message, before it has been understood. It joins `messages`
    # only once the model call succeeds - see Nodes.understand.
    input: str

    # The durable conversation. `operator.add` appends, which is why nothing
    # can be taken back out of it once added.
    messages: Annotated[list[dict], operator.add]

    # The agent's reply as a dict, plus a synthetic {"action": "unavailable"}
    # when the model could not be reached. The router reads `action`.
    reply: dict

    # Set by decide, and the only handle later nodes have on the payment.
    record_id: str

    # "invalid", "denied", "held" or "approved" - routes out of decide.
    decision: str

    # Set by human_approval, after the interrupt returns.
    approved: bool

    # What the user is told, and the kind of outcome it is. Always written by
    # code; the model never writes either.
    outcome: str
    kind: str

    # Policy extract ids behind a Q&A answer, e.g. ["P4"].
    citations: list[str]


# Cleared at the start of every turn. Without this, a turn that ends early
# inherits the previous turn's decision and routes on it.
PER_TURN_FIELDS: dict = {
    "record_id": "",
    "decision": "",
    "approved": False,
    "outcome": "",
    "kind": "",
    "citations": [],
}
