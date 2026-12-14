"""Ask the payments policy a question, and get an answer with citations.

Read-only, and deliberately not on the decision path: this answers questions
about `docs/policy/payments_policy.md`, the document describing the rules.
`config.yaml` remains the only thing that decides whether a payment happens.

Run:  python ask_policy.py "do I need approval for a 900 GBP payment?"
      python ask_policy.py          # three questions, one of each outcome
"""

from __future__ import annotations

import sys

from src.config.settings import load_api_key, load_settings
from src.llm.client import GeminiClient
from src.rag.policy_qa import PolicyQA

# One question per outcome: answered from the policy, in scope but not covered
# by it, and not a payments question at all.
EXAMPLES = [
    "Do I need approval for a 900 GBP payment?",
    "How do I process a refund to a customer?",
    "What is the capital of France?",
]


def banner(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def ask(qa: PolicyQA, question: str) -> None:
    print(f"\nQ: {question}")
    reply = qa.answer(question)
    print(f"   [{reply.kind}] {reply.message}")

    headings = {e.id: e.heading for e in qa.extracts}
    for extract_id in reply.citations:
        print(f"   cites {extract_id}: {headings.get(extract_id, '?')}")

    # The scores behind the decision, so a refusal is explainable rather than
    # just a message. Unfiltered, to show what fell below the floor.
    scored = qa.retrieve(question, min_similarity=0.0)
    print(
        "   scores "
        + "  ".join(f"{extract.id} {score:.3f}" for extract, score in scored)
    )


def main() -> int:
    settings = load_settings()
    client = GeminiClient(
        api_key=load_api_key(settings.llm.provider),
        model=settings.llm.model,
        max_tokens=settings.llm.max_tokens,
    )

    banner("Payments policy Q&A")
    qa = PolicyQA.from_path(client)
    print(f"Indexed {len(qa.extracts)} policy sections. Model {settings.llm.model}.")

    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else EXAMPLES
    for question in questions:
        ask(qa, question)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
