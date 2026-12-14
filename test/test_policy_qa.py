"""Policy Q&A, against a fake client: no network, no API key.

Retrieval is made deterministic by embedding each section as a basis vector,
so the fake can name the cosine similarity it wants the query to have with
each one. That keeps the tests about the floor, the ordering and the citation
check rather than about an embedding model's opinions.
"""

from types import SimpleNamespace

import pytest

from src.llm.client import TASK_DOCUMENT, TASK_QUERY, GeminiClient, LLMError
from src.rag.policy_qa import (
    MIN_SIMILARITY,
    POLICY_PATH,
    PolicyAnswer,
    PolicyQA,
    split_sections,
)

MARKDOWN = """# Payments Policy

## Approved categories

Equipment, salary and travel are permitted.

## Single payment limit

No single payment may exceed 1,000 GBP.

## Approval thresholds

Payments above 500 GBP are held for a human.

## Currencies

GBP, EUR and USD only.
"""


class FakeClient:
    """Embeds sections as basis vectors; the query gets the given similarities."""

    def __init__(self, similarities, answer=None):
        self.similarities = similarities
        self.answer = answer
        self.task_types: list[str] = []
        self.structured_calls = 0

    def embed(self, texts, *, task_type):
        self.task_types.append(task_type)
        count = len(self.similarities)
        if task_type == TASK_DOCUMENT:
            return [
                [1.0 if i == j else 0.0 for j in range(count + 1)]
                for i in range(len(texts))
            ]
        # The remainder keeps the query a unit vector, so each similarity is
        # exactly the cosine the test asked for.
        slack = max(0.0, 1.0 - sum(s * s for s in self.similarities))
        return [list(self.similarities) + [slack**0.5]]

    def structured(self, *, instruction, messages, schema):
        self.structured_calls += 1
        if self.answer is None:
            raise AssertionError("the model was called when it should not have been")
        return self.answer


def build(similarities, answer=None) -> tuple[PolicyQA, FakeClient]:
    client = FakeClient(similarities, answer)
    return PolicyQA.from_markdown(client, MARKDOWN), client


def answer_of(**overrides) -> PolicyAnswer:
    fields = {"answerable": True, "answer": "Yes.", "citations": ["P1"]}
    return PolicyAnswer(**{**fields, **overrides})


# --- chunking ---------------------------------------------------------------


def test_each_section_becomes_one_extract():
    extracts = split_sections(MARKDOWN)
    assert [e.id for e in extracts] == ["P1", "P2", "P3", "P4"]
    assert [e.heading for e in extracts] == [
        "Approved categories",
        "Single payment limit",
        "Approval thresholds",
        "Currencies",
    ]


def test_the_heading_stays_in_the_extract_text():
    # The body often refers to its subject only as "the limit", so a chunk
    # without its heading loses what the limit is about.
    equipment = split_sections(MARKDOWN)[0]
    assert equipment.text.startswith("Approved categories")
    assert "Equipment, salary and travel" in equipment.text


def test_the_shipped_policy_splits_into_sections():
    extracts = split_sections(POLICY_PATH.read_text(encoding="utf-8"))
    assert len(extracts) >= 5
    assert [e.id for e in extracts] == [f"P{i + 1}" for i in range(len(extracts))]
    assert all(e.text.strip() for e in extracts)
    assert len({e.heading for e in extracts}) == len(extracts)


def test_a_document_with_no_sections_is_refused():
    with pytest.raises(ValueError, match="no '## ' sections"):
        PolicyQA.from_markdown(FakeClient([1.0]), "# Title only\n\nSome prose.\n")


def test_sections_are_embedded_as_documents_and_questions_as_queries():
    qa, client = build([0.8, 0.1, 0.1, 0.1], answer_of())
    assert client.task_types == [TASK_DOCUMENT]
    qa.retrieve("anything")
    assert client.task_types == [TASK_DOCUMENT, TASK_QUERY]


# --- retrieval --------------------------------------------------------------


def test_retrieve_returns_hits_above_the_floor_closest_first():
    qa, _ = build([0.65, 0.7, 0.2, 0.1])
    hits = qa.retrieve("question")
    assert [e.id for e, _ in hits] == ["P2", "P1"]
    assert hits[0][1] == pytest.approx(0.7, abs=1e-3)


def test_retrieve_drops_everything_below_the_floor():
    below = MIN_SIMILARITY - 0.05
    qa, _ = build([below, below, below, below])
    assert qa.retrieve("question") == []


def test_k_limits_how_many_extracts_come_back():
    qa, _ = build([0.5, 0.49, 0.48, 0.47])
    assert len(qa.retrieve("question", k=2, min_similarity=0.0)) == 2


# --- answering --------------------------------------------------------------


def test_an_answer_grounded_in_a_retrieved_extract_is_returned():
    qa, client = build([0.8, 0.1, 0.1, 0.1], answer_of(answer="Yes, up to 1,000 GBP."))
    reply = qa.answer("what is the limit?")
    assert reply.kind == "answered"
    assert reply.message == "Yes, up to 1,000 GBP."
    assert reply.citations == ("P1",)
    assert client.structured_calls == 1


def test_nothing_retrieved_refuses_without_calling_the_model():
    # The floor exists to save this call, so the count is the assertion.
    qa, client = build([0.1, 0.1, 0.1, 0.1])
    reply = qa.answer("what is the capital of France?")
    assert reply.kind == "not_in_policy"
    assert reply.citations == ()
    assert client.structured_calls == 0


def test_the_model_declaring_it_unanswerable_is_a_refusal():
    qa, _ = build([0.8, 0.1, 0.1, 0.1], answer_of(answerable=False, answer="No idea."))
    reply = qa.answer("how do I process a refund?")
    assert reply.kind == "uncited"
    assert "cannot answer that reliably" in reply.message
    assert reply.citations == ()


def test_an_answer_citing_an_extract_it_was_not_given_is_discarded():
    # The guard that matters: only P1 was retrieved, so a citation of P7 is
    # invented and the answer cannot be shown, however plausible it reads.
    qa, _ = build([0.8, 0.1, 0.1, 0.1], answer_of(citations=["P7"]))
    reply = qa.answer("what is the limit?")
    assert reply.kind == "uncited"
    assert reply.citations == ()


def test_an_answer_citing_nothing_is_discarded():
    qa, _ = build([0.8, 0.1, 0.1, 0.1], answer_of(citations=[]))
    assert qa.answer("what is the limit?").kind == "uncited"


def test_a_partly_invented_citation_list_is_discarded():
    # P1 is real and P9 is not. Mixing them is still not grounded.
    qa, _ = build([0.8, 0.1, 0.1, 0.1], answer_of(citations=["P1", "P9"]))
    assert qa.answer("what is the limit?").kind == "uncited"


def test_repeated_citations_are_reported_once():
    qa, _ = build([0.8, 0.1, 0.1, 0.1], answer_of(citations=["P1", "P1"]))
    assert qa.answer("what is the limit?").citations == ("P1",)


def test_the_extracts_are_given_to_the_model_with_their_ids():
    seen = {}

    class Recorder(FakeClient):
        def structured(self, *, instruction, messages, schema):
            seen["instruction"] = instruction
            seen["question"] = messages[0].text
            return answer_of()

    client = Recorder([0.8, 0.7, 0.1, 0.1])
    qa = PolicyQA.from_markdown(client, MARKDOWN)
    qa.answer("what is the limit?")
    assert "[P1]" in seen["instruction"] and "[P2]" in seen["instruction"]
    assert "[P3]" not in seen["instruction"]  # below the floor, so not offered
    assert seen["question"] == "what is the limit?"


def test_the_same_index_can_be_reused_with_another_client():
    qa, first = build([0.8, 0.1, 0.1, 0.1], answer_of())
    second = FakeClient([0.8, 0.1, 0.1, 0.1], answer_of(answer="From the spare."))
    spare = qa.with_client(second)
    assert spare.answer("q").message == "From the spare."
    # The spare embedded the question only; the policy was not indexed again.
    assert second.task_types == [TASK_QUERY]
    assert first.structured_calls == 0


# --- the embedding call -----------------------------------------------------


def _client_returning(embeddings) -> GeminiClient:
    client = GeminiClient("test-key", "test-model", 128)
    client._client = SimpleNamespace(
        models=SimpleNamespace(embed_content=lambda **_: SimpleNamespace(
            embeddings=embeddings
        ))
    )
    return client


def test_embed_rejects_a_short_response():
    client = _client_returning([SimpleNamespace(values=[0.1, 0.2])])
    with pytest.raises(LLMError, match="1 embeddings for 2 texts"):
        client.embed(["one", "two"], task_type=TASK_DOCUMENT)


def test_embed_rejects_an_empty_vector():
    client = _client_returning([SimpleNamespace(values=None)])
    with pytest.raises(LLMError):
        client.embed(["one"], task_type=TASK_DOCUMENT)
