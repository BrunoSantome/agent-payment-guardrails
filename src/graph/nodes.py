"""The graph's nodes: thin wrappers over the services the project already has.

No rules live here. `PolicyEngine` still decides, `Ledger` still records,
`PaymentExecutor` still pays and `PolicyQA` still answers - this module only
moves data between them and the state, and writes the user-facing text.

The services arrive through the constructor rather than being imported, so a
test can pass fakes and the graph never knows the difference.
"""

from __future__ import annotations

from langgraph.types import interrupt

from src.guardrails.validation import IntentValidationError, validate_intent
from src.llm.client import LLMError, Message
from src.payment.executor import PaymentExecutionError
from src.payment.models import Decision, PaymentState, format_amount
from src.graph.state import PER_TURN_FIELDS, FlowState


class Nodes:
    def __init__(self, agent, policy, ledger, executor, policy_qa) -> None:
        self._agent = agent
        self._policy = policy
        self._ledger = ledger
        self._executor = executor
        self._policy_qa = policy_qa

    # --- routing ------------------------------------------------------------

    def understand(self, state: FlowState) -> dict:
        """Route the message, and extract the payment if there is one.

        The user's message is added to the conversation only after the model
        call succeeds. Left in on failure it would be answered by a later turn:
        that is the bug that paid Apple when asked to pay Deloitte. Here it
        cannot even be removed afterwards, because `messages` appends.
        """
        text = state.get("input", "")
        history = [*state.get("messages", []), {"role": "user", "text": text}]

        try:
            reply = self._agent.respond(
                [Message(m["role"], m["text"]) for m in history]
            )
        except LLMError as exc:
            return {
                **PER_TURN_FIELDS,
                "reply": {"action": "unavailable"},
                "kind": "unavailable",
                "outcome": (
                    f"The agent is unavailable, so your request was not "
                    f"processed. Please send it again. ({exc})"
                ),
            }

        return {
            **PER_TURN_FIELDS,
            "messages": [{"role": "user", "text": text}],
            "reply": reply.model_dump(),
            "outcome": reply.message,
            "kind": "clarify",
        }

    # --- the payment path ---------------------------------------------------

    def decide(self, state: FlowState) -> dict:
        """Validate, evaluate, record. The only side effect before the pause."""
        try:
            intent = validate_intent(state["reply"].get("intent") or {})
        except IntentValidationError as exc:
            return {
                "decision": "invalid",
                "kind": "invalid",
                "outcome": f"That intent cannot be used: {exc}",
            }

        evaluation = self._policy.evaluate(intent, self._ledger)
        record = self._ledger.record(intent, evaluation)

        if evaluation.decision is Decision.DENIED:
            return {
                "record_id": record.id,
                "decision": "denied",
                "kind": "denied",
                "outcome": f"Denied: {evaluation.reason}",
            }
        if evaluation.decision is Decision.REQUIRES_APPROVAL:
            return {
                "record_id": record.id,
                "decision": "held",
                "kind": "held",
                "outcome": (
                    f"Held for approval ({record.id}): {evaluation.reason}"
                ),
            }
        return {"record_id": record.id, "decision": "approved", "kind": "approved"}

    def human_approval(self, state: FlowState) -> dict:
        """Pause until a person answers. Nothing above the interrupt has effect.

        On resume the node runs again from the top, so the interrupt is the
        first statement: anything before it would happen twice. The ledger
        write already happened in decide, which is why decide comes first.
        """
        answer = interrupt(
            {"payment_id": state["record_id"], "summary": state.get("outcome", "")}
        )

        # Everything from here runs only once, after a person has answered.
        decision = answer if isinstance(answer, dict) else {"approve": bool(answer)}
        record = self._ledger.get(state["record_id"])
        if record is None:
            return {"approved": False, **self._lost(state)}

        if decision.get("approve"):
            record.transition_to(PaymentState.APPROVED)
            return {"approved": True}

        reason = decision.get("reason") or "No reason given."
        record.transition_to(PaymentState.DENIED)
        record.rejection_reason = reason
        return {
            "approved": False,
            "kind": "denied",
            "outcome": f"Denied by a human: {reason}",
        }

    def execute(self, state: FlowState) -> dict:
        record = self._ledger.get(state["record_id"])
        if record is None:
            return self._lost(state)
        try:
            receipt = self._executor.execute(record)
        except PaymentExecutionError as exc:
            return {"kind": "failed", "outcome": f"Payment failed: {exc}"}
        return {
            "kind": "executed",
            "outcome": (
                f"Paid {format_amount(receipt.amount_minor, receipt.currency)} "
                f"to {receipt.beneficiary}. Receipt {receipt.transaction_id}."
            ),
        }

    @staticmethod
    def _lost(state: FlowState) -> dict:
        """The checkpoint outlived the payment it refers to.

        LangGraph makes the *orchestration* durable, not the services behind
        it. Resume a held payment in a new process and the graph knows exactly
        where it was, while this project's in-memory ledger has nothing under
        that id. A persistent ledger is what closes the gap; until then this
        says so instead of raising AttributeError on a None.
        """
        return {
            "kind": "failed",
            "outcome": (
                f"Payment {state.get('record_id')} is no longer on file. The "
                f"graph's checkpoint survived, but the in-memory ledger did "
                f"not - a restart loses the payment it refers to."
            ),
        }

    # --- the question path --------------------------------------------------

    def policy_qa(self, state: FlowState) -> dict:
        """Answer from the written policy.

        Deliberately the user's own words, not `reply.message`: retrieval is
        phrasing-sensitive - one extra word moved the right section from rank
        1 to rank 4 in testing - so paraphrasing through the model would
        change what gets retrieved for no benefit.
        """
        try:
            answer = self._policy_qa.answer(state.get("input", ""))
        except LLMError as exc:
            return {
                "kind": "unavailable",
                "outcome": f"The policy tool is unavailable. ({exc})",
            }

        cited = (
            f" (policy extracts: {', '.join(answer.citations)})"
            if answer.citations
            else ""
        )
        return {
            "kind": answer.kind,
            "outcome": f"{answer.message}{cited}",
            "citations": list(answer.citations),
        }

    # --- the single exit ----------------------------------------------------

    def respond(self, state: FlowState) -> dict:
        """Append the outcome to the conversation. Every path ends here.

        Thin on purpose. One exit means one place the conversation grows, and
        one place to add audit or logging later. It also keeps the feedback
        loop: the outcome becomes a model turn, so a denial is in the history
        the agent reads on the next turn and can revise against.
        """
        return {"messages": [{"role": "model", "text": state.get("outcome", "")}]}
