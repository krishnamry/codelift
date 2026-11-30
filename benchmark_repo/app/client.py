"""SDK Client Wrapper for OpenAI v0."""

import os
import openai

# Module-level configuration (v0 pattern)
openai.api_key = os.getenv("OPENAI_API_KEY", "dummy-api-key")
openai.api_base = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")


def get_completion(prompt: str, model: str = "gpt-3.5-turbo") -> str:
    """Execute chat completion using openai v0 API."""
    response = openai.ChatCompletion.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    # v0 dictionary envelope access
    return response["choices"][0]["message"]["content"]
