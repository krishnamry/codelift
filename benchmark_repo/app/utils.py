"""Utility functions including SDK version lookup."""

import openai


def get_sdk_version() -> str:
    """Return the installed SDK version via direct attribute access."""
    # 1-to-1 rename target for libcst: openai.version.VERSION -> openai.__version__
    return openai.version.VERSION


def format_prompt(text: str) -> str:
    """Format and strip whitespace from prompt text."""
    return text.strip()
