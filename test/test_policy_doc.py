"""The policy document must agree with the config that is actually enforced.

`config.yaml` decides payments; `payments_policy.md` describes those rules in
prose and is what the Q&A tool retrieves from. Nothing in the code stops the
two drifting apart, and a document that disagrees with the engine is worse
than no document: the Q&A tool would cite a figure nobody enforces.

So the figures are checked both ways. Every limit in the config must appear in
the document, and the document may contain no other figure - which is what
catches a stale number left behind when a limit changes.
"""

import re

from src.config.settings import load_settings
from src.rag.policy_qa import POLICY_PATH

POLICY = POLICY_PATH.read_text(encoding="utf-8")

# "1,000" and "24" alike; the thousands separator is optional.
_FIGURE = re.compile(r"\b\d[\d,]*\b")


def _figures(text: str) -> set[int]:
    return {int(m.group().replace(",", "")) for m in _FIGURE.finditer(text)}


def _enforced_figures() -> set[int]:
    guardrails = load_settings().guardrails
    return {
        int(guardrails.max_transaction_amount),
        int(guardrails.auto_approval_threshold),
        int(guardrails.cumulative.limit),
        int(guardrails.cumulative.window_hours),
    }


def test_the_document_states_every_enforced_limit():
    missing = _enforced_figures() - _figures(POLICY)
    assert not missing, (
        f"config.yaml enforces {sorted(missing)}, which the policy document "
        f"does not mention. Update docs/policy/payments_policy.md."
    )


def test_the_document_states_no_figure_that_is_not_enforced():
    extra = _figures(POLICY) - _enforced_figures()
    assert not extra, (
        f"The policy document states {sorted(extra)}, which config.yaml does "
        f"not enforce. A limit was probably changed in one place only."
    )


def test_the_document_lists_the_allowed_categories():
    guardrails = load_settings().guardrails
    lowered = POLICY.lower()
    assert all(c.lower() in lowered for c in guardrails.allowed_categories)


def test_the_document_lists_the_allowed_currencies():
    guardrails = load_settings().guardrails
    assert all(c in POLICY for c in guardrails.allowed_currencies)
