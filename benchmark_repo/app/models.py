"""Data models forming a circular import with services."""

from typing import Optional, Any
import app.services


class AnalysisReport:
    """Report data model holding raw text and processed summary."""

    def __init__(self, raw_text: str, summary: Optional[str] = None):
        self.raw_text = raw_text
        if summary is not None:
            self.summary = summary
        else:
            self.summary = app.services.summarize_text(raw_text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "summary": self.summary,
        }
