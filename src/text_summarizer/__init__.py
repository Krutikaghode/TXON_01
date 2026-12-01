"""Summarize short text into a one-line summary and three bullet-point takeaways."""

from text_summarizer.models import Summary
from text_summarizer.summarizer import summarize

__all__ = ["Summary", "summarize"]
__version__ = "0.1.0"
