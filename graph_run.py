"""The same flow as scripted_run.py, run through the LangGraph graph.

What this demonstrates that scripted_run.py cannot: a payment above the
threshold suspends the run at `human_approval`, the conversation is written to
SQLite, and a second, separate `invoke` resumes it. Between the two the graph
holds nothing in memory - the pause is a checkpoint on disk, not a function
waiting to return.

Run:  python graph_run.py
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from src.agent.intent_agent import IntentAgent
from src.config.settings import load_api_key, load_settings
from src.graph.build import awaiting_approval, build_graph
from src.graph.nodes import Nodes
from src.guardrails.policy import PolicyEngine
from src.llm.client import GeminiClient
from src.payment.executor import PaymentExecutor
from src.payment.models import format_amount
from src.rag.policy_qa import PolicyQA
from src.store.ledger import Ledger

CHECKPOINTS = Path("data/checkpoints.db")


def banner(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def build(settings, checkpointer):
    client = GeminiClient(
        api_key=load_api_key(settings.llm.provider),
        model=settings.llm.model,
        max_tokens=settings.llm.max_tokens,
    )
    ledger = Ledger()
    nodes = Nodes(
        agent=IntentAgent(
            client,
            categories=settings.guardrails.allowed_categories,
            currencies=settings.guardrails.allowed_currencies,
        ),
        policy=PolicyEngine(settings.guardrails),
        ledger=ledger,
        executor=PaymentExecutor(),
        policy_qa=PolicyQA.from_path(client),
    )
    return build_graph(nodes, checkpointer), ledger


def turn(graph, config, text: str) -> dict:
    """One user turn. Prints the request before the call, so a slow model shows."""
    print(f"\nuser  > {text}")

    pending = awaiting_approval(graph, config)
    if pending:
        print(
            f"system> [blocked] {pending} is waiting for a human. Approve or "
            f"reject it before sending anything else."
        )
        return graph.get_state(config).values

    state = graph.invoke({"input": text}, config)
    if state.get("__interrupt__"):
        pending = state["__interrupt__"][0].value
        print(f"system> [paused] waiting on a human for {pending['payment_id']}")
        print(f"        {pending['summary']}")
    else:
        print(f"system> [{state.get('kind')}] {state.get('outcome')}")
    return state


def main() -> int:
    settings = load_settings()
    CHECKPOINTS.parent.mkdir(exist_ok=True)
    connection = sqlite3.connect(CHECKPOINTS, check_same_thread=False)

    checkpointer = SqliteSaver(connection)
    try:
        graph, ledger = build(settings, checkpointer)
        # A fresh thread each run, so a re-run starts a new conversation
        # rather than continuing the last one.
        thread = f"demo-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
        config = {"configurable": {"thread_id": thread}}
        print(f"Thread {thread}, checkpointed to {CHECKPOINTS}")

        banner("1. Denied by policy, then revised by the agent")
        turn(graph, config, "Pay Apple £5,000 for new MacBooks for the design team")
        turn(graph, config, "Too much. Just one MacBook, £400")

        banner("2. A question about the rules, answered from the policy")
        turn(graph, config, "who has to approve a payment over £500?")

        banner("3. Held for a human - the run suspends here")
        turn(graph, config, "Pay British Airways £800 for the Berlin sales trip")

        pending = graph.get_state(config)
        print(f"\n        graph is paused at: {pending.next}")
        print("        the graph state is in SQLite, not in this process")
        print("        (the ledger, however, is still in memory - see README)")

        banner("4. A person approves, in a separate invocation")
        resumed = graph.invoke(Command(resume={"approve": True}), config)
        print(f"system> [{resumed.get('kind')}] {resumed.get('outcome')}")

        banner("The conversation the graph kept")
        for message in graph.get_state(config).values["messages"]:
            print(f"  {message['role']:<6} {message['text'][:62]}")

        banner("The ledger")
        for record in ledger.all():
            print(
                f"  {record.id}  {record.state.value:<9} "
                f"{format_amount(record.intent.amount_minor, record.intent.currency):>12}"
                f"  {record.intent.beneficiary}"
            )
    finally:
        connection.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
