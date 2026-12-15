"""The payment flow as a graph.

Same services and same rules as `PaymentFlow`; only the wiring differs. What
the graph adds is a durable pause: `human_approval` suspends the run, and the
conversation is written to the checkpointer, so a held payment can wait for a
person across a process restart instead of living in a Python list in a
process that has to stay alive.

    START -> understand ─┬─ clarify ─────────────────► respond -> END
                         ├─ unavailable ─────────────► respond
                         ├─ policy_question -> policy_qa ─► respond
                         └─ propose -> decide ─┬─ invalid ──► respond
                                               ├─ denied ───► respond
                                               ├─ held -> human_approval ─┬─► execute
                                               │                          └─► respond
                                               └─ approved -> execute ────► respond

Only the policy engine decides, and only a person releases a held payment:
there is no edge from `decide` to `execute` for a held payment, and none from
`human_approval` to `execute` that does not pass through a human's answer.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from src.graph.state import FlowState

# Where `understand` sends the turn, keyed by the agent's action. "unavailable"
# is ours, not the model's: it is set when the model could not be reached.
ROUTES_FROM_UNDERSTAND = {
    "propose": "decide",
    "policy_question": "policy_qa",
    "clarify": "respond",
    "unavailable": "respond",
}

# Where `decide` sends the turn. Everything except "approved" and "held" is
# already finished and goes straight to the response.
ROUTES_FROM_DECIDE = {
    "approved": "execute",
    "held": "human_approval",
    "denied": "respond",
    "invalid": "respond",
}


# The node a held payment waits at. Named because callers have to test for it.
AWAITING = "human_approval"


def awaiting_approval(graph, config) -> str | None:
    """The payment this conversation is waiting on, or None.

    Call this before sending new input. Resuming takes a `Command`; a plain
    input on a paused thread is treated as a fresh turn instead, which walks
    the graph from the start and drops the pending approval. The payment then
    stays `held` with nothing pointing at it - recoverable only by rewinding
    the thread's checkpoint history, which no normal code path does.

    LangGraph cannot guard this itself: by the time a node runs, the pending
    task is already gone. So the check belongs to whoever drives the graph.
    """
    snapshot = graph.get_state(config)
    if AWAITING not in snapshot.next:
        return None
    return snapshot.values.get("record_id", "")


def build_graph(nodes, checkpointer):
    """Wire the nodes. `nodes` carries the services; this holds no logic."""
    graph = StateGraph(FlowState)

    graph.add_node("understand", nodes.understand)
    graph.add_node("decide", nodes.decide)
    graph.add_node("human_approval", nodes.human_approval)
    graph.add_node("execute", nodes.execute)
    graph.add_node("policy_qa", nodes.policy_qa)
    graph.add_node("respond", nodes.respond)

    graph.add_edge(START, "understand")
    graph.add_conditional_edges(
        "understand",
        lambda state: state["reply"]["action"],
        ROUTES_FROM_UNDERSTAND,
    )
    graph.add_conditional_edges(
        "decide",
        lambda state: state["decision"],
        ROUTES_FROM_DECIDE,
    )
    graph.add_conditional_edges(
        "human_approval",
        lambda state: "execute" if state["approved"] else "respond",
        {"execute": "execute", "respond": "respond"},
    )
    graph.add_edge("execute", "respond")
    graph.add_edge("policy_qa", "respond")
    graph.add_edge("respond", END)

    return graph.compile(checkpointer=checkpointer)
