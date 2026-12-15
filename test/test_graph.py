"""The flow as a graph, against a fake model and an in-memory checkpointer.

No network and no API key: the agent's client and the policy Q&A are fakes,
while the policy engine, ledger and executor are the real ones - the point of
the graph is the wiring, so the things being wired stay real.
"""

from decimal import Decimal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from src.agent.intent_agent import AgentReply, IntentAgent, IntentDraft
from src.config.settings import CumulativeLimit, GuardrailSettings
from src.graph.build import awaiting_approval, build_graph
from src.graph.nodes import Nodes
from src.guardrails.policy import PolicyEngine
from src.llm.client import LLMError
from src.payment.executor import PaymentExecutor
from src.payment.models import PaymentState
from src.rag.policy_qa import PolicyReply
from src.store.ledger import Ledger

GUARDRAILS = GuardrailSettings(
    max_transaction_amount=Decimal("1000"),
    auto_approval_threshold=Decimal("500"),
    cumulative=CumulativeLimit(window_hours=24, scope="beneficiary", limit=Decimal("5000")),
    allowed_categories=("equipment", "travel"),
    allowed_currencies=("GBP",),
)


class ScriptedLLM:
    """Replies in order. `None` raises, standing in for an outage."""

    def __init__(self, *replies) -> None:
        self._replies = list(replies)

    def structured(self, **kwargs):
        reply = self._replies.pop(0)
        if reply is None:
            raise LLMError("transport exploded")
        return reply


class FakePolicyQA:
    """Records the question it was asked, so the wiring can be checked."""

    def __init__(self, reply: PolicyReply | None = None) -> None:
        self.asked: list[str] = []
        self._reply = reply or PolicyReply(
            "answered", "Payments above 500 GBP need a human.", ("P4",)
        )

    def answer(self, question, k=4):
        self.asked.append(question)
        return self._reply


def propose(amount, beneficiary="Apple", category="equipment", currency="GBP"):
    return AgentReply(
        action="propose",
        intent=IntentDraft(
            amount=amount,
            currency=currency,
            beneficiary=beneficiary,
            category=category,
            justification="Kit for the new starter",
        ),
        message=f"Paying {beneficiary} {amount} {currency}.",
    )


def ask(message="What is the limit?"):
    return AgentReply(action="policy_question", intent=None, message=message)


def build(*replies, policy_qa=None, gateway=None):
    """A compiled graph, its ledger, its fake Q&A and a fresh thread."""
    ledger = Ledger()
    qa = policy_qa or FakePolicyQA()
    nodes = Nodes(
        agent=IntentAgent(
            ScriptedLLM(*replies),
            categories=GUARDRAILS.allowed_categories,
            currencies=GUARDRAILS.allowed_currencies,
        ),
        policy=PolicyEngine(GUARDRAILS),
        ledger=ledger,
        executor=PaymentExecutor(gateway) if gateway else PaymentExecutor(),
        policy_qa=qa,
    )
    graph = build_graph(nodes, InMemorySaver())
    return graph, ledger, qa, {"configurable": {"thread_id": "test"}}


# --- the three required paths ----------------------------------------------


def test_a_payment_over_the_maximum_is_denied_and_never_executed():
    graph, ledger, _, config = build(propose("5000"))
    state = graph.invoke({"input": "Pay Apple £5,000"}, config)

    assert state["kind"] == "denied"
    assert "exceeds" in state["outcome"]
    assert ledger.get(state["record_id"]).state is PaymentState.DENIED
    assert not state.get("__interrupt__")


def test_a_payment_above_the_threshold_pauses_for_a_human():
    graph, ledger, _, config = build(propose("800"))
    state = graph.invoke({"input": "Pay Apple £800"}, config)

    # The run stopped rather than returning an outcome.
    assert state["__interrupt__"][0].value["payment_id"] == state["record_id"]
    assert graph.get_state(config).next == ("human_approval",)
    assert ledger.get(state["record_id"]).state is PaymentState.HELD


def test_a_held_payment_executes_when_a_person_approves():
    graph, ledger, _, config = build(propose("800"))
    held = graph.invoke({"input": "Pay Apple £800"}, config)

    state = graph.invoke(Command(resume={"approve": True}), config)

    assert state["kind"] == "executed"
    record = ledger.get(held["record_id"])
    assert record.state is PaymentState.EXECUTED
    assert record.receipt is not None
    assert graph.get_state(config).next == ()


def test_a_held_payment_a_person_refuses_is_never_executed():
    graph, ledger, _, config = build(propose("800"))
    held = graph.invoke({"input": "Pay Apple £800"}, config)

    state = graph.invoke(
        Command(resume={"approve": False, "reason": "Buy it on the company card"}),
        config,
    )

    assert state["kind"] == "denied"
    record = ledger.get(held["record_id"])
    assert record.state is PaymentState.DENIED
    assert record.receipt is None
    # Both reasons survive: the policy's and the person's.
    assert record.rejection_reason == "Buy it on the company card"
    assert "above the 500.00 GBP" in record.reason


def test_a_policy_question_is_answered_without_touching_the_ledger():
    graph, ledger, qa, config = build(ask())
    state = graph.invoke({"input": "who approves a payment over £500?"}, config)

    assert state["kind"] == "answered"
    assert state["citations"] == ["P4"]
    assert "P4" in state["outcome"]
    assert len(ledger) == 0
    # The user's own words, not the model's paraphrase: retrieval is
    # phrasing-sensitive, so the question must not be rewritten on the way in.
    assert qa.asked == ["who approves a payment over £500?"]


# --- the routes that collapse in the diagram but must still work ------------


def test_an_unreachable_model_routes_to_the_response():
    graph, ledger, _, config = build(None)
    state = graph.invoke({"input": "Pay Apple £400"}, config)

    assert state["kind"] == "unavailable"
    assert "send it again" in state["outcome"]
    assert len(ledger) == 0


def test_a_malformed_intent_routes_to_the_response():
    graph, ledger, _, config = build(propose("not-a-number"))
    state = graph.invoke({"input": "Pay Apple some money"}, config)

    assert state["kind"] == "invalid"
    assert len(ledger) == 0


# --- the bug this flow already had once -------------------------------------


def test_a_failed_model_call_leaves_nothing_in_the_conversation():
    """The request must not linger for a later turn to answer.

    A message left in the history with no reply was answered by a later call,
    which paid the wrong beneficiary. `messages` appends and cannot un-append,
    so the message is added only after the call succeeds.
    """
    graph, _, _, config = build(None, propose("400"))

    graph.invoke({"input": "Pay Deloitte £300"}, config)
    messages = graph.get_state(config).values["messages"]
    assert [m["role"] for m in messages] == ["model"]  # the outage note only
    assert not [m for m in messages if m["role"] == "user"]

    graph.invoke({"input": "Pay Apple £400"}, config)
    texts = [m["text"] for m in graph.get_state(config).values["messages"]]
    assert "Pay Deloitte £300" not in texts


def test_the_outage_note_is_kept_unlike_in_paymentflow():
    """A deliberate difference between the two orchestrators.

    `PaymentFlow` returns the outage result without touching the history, so
    the turn vanishes. The graph routes every path through `respond`, so the
    conversation records that a request was not processed. Neither can
    reintroduce the bug - that needed an unanswered *user* message - and
    saying so is friendlier than silence.
    """
    graph, _, _, config = build(None)
    graph.invoke({"input": "Pay Deloitte £300"}, config)

    messages = graph.get_state(config).values["messages"]
    assert len(messages) == 1
    assert messages[0]["role"] == "model"
    assert "not processed" in messages[0]["text"]


# --- the pause has to be respected by whoever drives the graph ---------------


def test_awaiting_approval_names_the_payment_being_waited_on():
    graph, _, _, config = build(propose("800"))
    assert awaiting_approval(graph, config) is None

    held = graph.invoke({"input": "Pay Apple £800"}, config)
    assert awaiting_approval(graph, config) == held["record_id"]

    graph.invoke(Command(resume={"approve": True}), config)
    assert awaiting_approval(graph, config) is None


def test_new_input_while_paused_abandons_the_pending_approval():
    """Why awaiting_approval exists. Resuming needs a Command, not an input.

    A plain input on a paused thread is treated as a new turn: the graph walks
    from the start and the pending approval is dropped, leaving the payment
    held with nothing pointing at it.
    """
    graph, ledger, _, config = build(propose("800"), propose("50"))
    held = graph.invoke({"input": "Pay Apple £800"}, config)

    graph.invoke({"input": "Pay Apple £50"}, config)

    assert graph.get_state(config).next == ()  # the interrupt is gone
    assert ledger.get(held["record_id"]).state is PaymentState.HELD
