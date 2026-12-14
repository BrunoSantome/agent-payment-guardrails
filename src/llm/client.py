"""Gemini access.

One method: send a conversation and a schema, get back a validated object.
Wrapping the SDK keeps it out of the rest of the system and gives the tests
something to stand in for.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

from google import genai
from google.genai import types
from pydantic import BaseModel


class LLMError(Exception):
    """No usable structured response came back from the provider."""


@dataclass(frozen=True)
class Message:
    """One turn of the conversation.

    Gemini needs every turn labelled: "user" for the person's requests,
    "model" for our side of the exchange. Without it the model cannot tell
    what it was told from what it said - which matters when the previous turn
    was a denial it now has to work around.
    """

    role: str
    text: str


# A slow model would otherwise hang indefinitely. This bounds the wait; it
# does not retry.
REQUEST_TIMEOUT_MS = 30_000

# Retrieval embeddings. A fixed provider capability rather than something
# this project tunes, so it is not in config.yaml beside the chat model.
EMBED_MODEL = "gemini-embedding-001"
TASK_DOCUMENT = "RETRIEVAL_DOCUMENT"
TASK_QUERY = "RETRIEVAL_QUERY"


class GeminiClient:
    def __init__(self, api_key: str, model: str, max_tokens: int) -> None:
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
        )
        self._model = model
        self._max_tokens = max_tokens

    def structured(
        self, *, instruction: str, messages: Sequence[Message], schema: type[BaseModel]
    ) -> BaseModel:
        """Return an instance of `schema`, or raise LLMError.

        Gemini is constrained to the schema, so there is no JSON parsing or
        retrying on malformed output anywhere in this project.
        """
        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=[
                    types.Content(role=m.role, parts=[types.Part(text=m.text)])
                    for m in messages
                ],
                config=types.GenerateContentConfig(
                    system_instruction=instruction,
                    response_mime_type="application/json",
                    response_schema=schema,  # the output must match this.
                    max_output_tokens=self._max_tokens,
                    # Extraction, not brainstorming.
                    temperature=0.0,  # the least random setting, the more deterministic as possible.
                ),
            )
        except Exception as exc:
            # The SDK raises many transport and API error types; the caller
            # only needs to know the request did not work.
            raise LLMError(f"Gemini request failed: {exc}") from exc

        if response.parsed is None:
            raise LLMError(
                f"Gemini returned no usable JSON: {(response.text or '')[:200]!r}"
            )
        return response.parsed

    def embed(self, texts: Sequence[str], *, task_type: str) -> list[list[float]]:
        """Embed texts for retrieval, in the order given.

        `task_type` is asymmetric on purpose: a document is embedded as
        TASK_DOCUMENT and a question as TASK_QUERY, which places a question
        near the text that answers it rather than near text that merely
        resembles it.
        """
        try:
            response = self._client.models.embed_content(
                model=EMBED_MODEL,
                contents=list(texts),
                config=types.EmbedContentConfig(task_type=task_type),
            )
        except Exception as exc:
            raise LLMError(f"Gemini embedding failed: {exc}") from exc

        embeddings = response.embeddings or []
        if len(embeddings) != len(texts) or any(e.values is None for e in embeddings):
            raise LLMError(
                f"Gemini returned {len(embeddings)} embeddings for {len(texts)} texts"
            )
        return [list(e.values) for e in embeddings]
