from __future__ import annotations

from text_summarizer.models import Summary
from text_summarizer.parser import ParseError, parse_response
from text_summarizer.prompts import build_messages
from text_summarizer.providers import Provider

MAX_INPUT_CHARS = 20_000


def summarize(text: str, provider: Provider, retries: int = 1) -> Summary:
    """Summarize text with the given provider.

    If the reply does not match the expected format, the request is retried
    up to ``retries`` more times before the parse error is raised.
    """
    text = text.strip()
    if not text:
        raise ValueError("There is no text to summarize.")
    if len(text) > MAX_INPUT_CHARS:
        raise ValueError(
            f"The text is {len(text):,} characters. The limit is {MAX_INPUT_CHARS:,} for short articles."
        )

    messages = build_messages(text)
    last_error: ParseError | None = None
    attempts = retries + 1 if provider.retry_on_bad_format else 1
    for _ in range(attempts):
        raw = provider.complete(messages)
        try:
            return parse_response(raw, provider=provider.name, model=provider.model)
        except ParseError as exc:
            last_error = exc
    assert last_error is not None
    raise last_error
