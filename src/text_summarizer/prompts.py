"""System and user prompts sent to the model.

The response format is fixed so it can be parsed reliably:

    SUMMARY: <one or two sentences>
    TAKEAWAYS:
    - <takeaway 1>
    - <takeaway 2>
    - <takeaway 3>
"""

from __future__ import annotations

SYSTEM_PROMPT = """You are a precise assistant that summarizes text.

Rules:
- Use only information that is in the text. Do not add facts or opinions.
- Write in plain, neutral English.
- The summary is one or two sentences.
- Give exactly 3 takeaways. Each one is a single sentence of at most 25 words.
- Reply in exactly this format and nothing else:

SUMMARY: <summary>
TAKEAWAYS:
- <takeaway 1>
- <takeaway 2>
- <takeaway 3>"""

USER_PROMPT_TEMPLATE = """Summarize the text between the <text> tags.

<text>
{text}
</text>"""


def build_messages(text: str) -> list[dict[str, str]]:
    """Return the chat messages for a summarization request."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(text=text.strip())},
    ]
