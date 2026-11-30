"""Service layer calling SDK client and raising SDK exceptions."""

import openai
from app.client import get_completion
from app.models import AnalysisReport
from app.utils import format_prompt, get_sdk_version


def summarize_text(text: str) -> str:
    """Summarize text with error handling for SDK exceptions."""
    clean_text = format_prompt(text)
    try:
        return get_completion(f"Summarize: {clean_text}")
    except openai.error.OpenAIError as e:
        # Behavioral change: old v0 exception module
        raise RuntimeError(f"SDK failure: {e}")


def create_report(text: str) -> AnalysisReport:
    """Create an AnalysisReport instance (circular dependency)."""
    return AnalysisReport(raw_text=text)
