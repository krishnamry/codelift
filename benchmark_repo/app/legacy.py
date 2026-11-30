"""Legacy module uncovered by tests (should trigger NEEDS REVIEW)."""

import openai


def legacy_embedding_request(text: str) -> list[float]:
    """Legacy embedding lookup never executed by pytest suite."""
    response = openai.Embedding.create(
        input=text,
        model="text-embedding-ada-002",
    )
    return response["data"][0]["embedding"]
