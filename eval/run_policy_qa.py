"""Run eval/policy_qa.jsonl against the policy Q&A and report the numbers.

Each case says whether the policy can answer the question, and for the ones it
can, which section should be cited. Scoring is deliberately strict: an answer
counts only if it cites the expected section.

Gemini's free tier returns 503 under load, so a failed call is retried once on
a fallback model. That is scaffolding for this script, not behaviour of the
system under test.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.settings import load_api_key, load_settings  # noqa: E402
from src.llm.client import GeminiClient, LLMError  # noqa: E402
from src.rag.policy_qa import MIN_SIMILARITY, PolicyQA  # noqa: E402

CASES = Path(__file__).with_name("policy_qa.jsonl")
FALLBACK_MODEL = "gemini-3.5-flash-lite"


def main() -> int:
    settings = load_settings()
    key = load_api_key(settings.llm.provider)
    qa = PolicyQA.from_path(
        GeminiClient(key, settings.llm.model, settings.llm.max_tokens)
    )
    spare = PolicyQA(
        GeminiClient(key, FALLBACK_MODEL, settings.llm.max_tokens),
        qa._extracts,
        qa._index,
    )

    cases = [json.loads(line) for line in CASES.read_text().splitlines() if line.strip()]
    print(f"{len(cases)} cases · model {settings.llm.model} · floor {MIN_SIMILARITY}\n")
    print(f"{'ok':>3} {'top':>6} {'kind':<14} {'cited':<10} question")

    answered_right = refused_right = 0
    for case in cases:
        question, expect = case["question"], case["expect"]
        # Unfiltered, so a floor-rejected question still shows its score.
        top = max((s for _, s in qa.retrieve(question, min_similarity=0.0)), default=0.0)
        try:
            reply = qa.answer(question)
        except LLMError:
            reply = spare.answer(question)

        if expect == "answer":
            good = reply.kind == "answered" and case["section"] in reply.citations
            answered_right += good
        else:
            good = reply.kind != "answered"
            refused_right += good

        cited = ",".join(reply.citations) or "-"
        want = "" if good else f"  <- wanted {expect} {case['section'] or ''}".rstrip()
        print(
            f"{'  .' if good else '  X'} {top:6.3f} {reply.kind:<14} {cited:<10} "
            f"{question}{want}"
        )

    wanted_answer = sum(c["expect"] == "answer" for c in cases)
    wanted_refuse = len(cases) - wanted_answer
    print(
        f"\nanswered with the right section: {answered_right}/{wanted_answer}"
        f"\nrefused when uncovered:          {refused_right}/{wanted_refuse}"
    )
    return 0 if answered_right == wanted_answer and refused_right == wanted_refuse else 1


if __name__ == "__main__":
    raise SystemExit(main())
