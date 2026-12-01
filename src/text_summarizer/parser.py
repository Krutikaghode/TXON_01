"""Turn the raw model reply into a Summary."""

from __future__ import annotations

import re

from text_summarizer.models import Summary

EXPECTED_TAKEAWAYS = 3

_SUMMARY_RE = re.compile(r"^\s*\**\s*summary\s*\**\s*:\s*\**\s*(.*)$", re.IGNORECASE)
_TAKEAWAYS_RE = re.compile(r"^\s*\**\s*(key\s+)?takeaways\s*\**\s*:?\s*\**\s*$", re.IGNORECASE)
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*\S)\s*$")


class ParseError(ValueError):
    """Raised when the model reply does not follow the expected format."""


def parse_response(raw: str, provider: str = "", model: str = "") -> Summary:
    """Parse a reply in the SUMMARY / TAKEAWAYS format.

    Extra takeaways beyond three are dropped. Fewer than three is an error,
    because the output contract promises exactly three.
    """
    if not raw or not raw.strip():
        raise ParseError("The model returned an empty response.")

    summary_lines: list[str] = []
    takeaways: list[str] = []
    in_takeaways = False

    for line in raw.strip().splitlines():
        if not line.strip():
            continue
        if match := _SUMMARY_RE.match(line):
            in_takeaways = False
            summary_lines.append(match.group(1))
        elif _TAKEAWAYS_RE.match(line):
            in_takeaways = True
        elif bullet := _BULLET_RE.match(line):
            in_takeaways = True
            takeaways.append(_clean(bullet.group(1)))
        elif in_takeaways and takeaways:
            # A bullet that wrapped onto the next line.
            takeaways[-1] = _clean(f"{takeaways[-1]} {line}")
        elif not in_takeaways:
            summary_lines.append(line)

    summary = _clean(" ".join(summary_lines))
    if not summary:
        raise ParseError("Could not find a summary in the model response.")
    if len(takeaways) < EXPECTED_TAKEAWAYS:
        raise ParseError(f"Expected {EXPECTED_TAKEAWAYS} takeaways but found {len(takeaways)}.")

    return Summary(
        summary=summary,
        takeaways=takeaways[:EXPECTED_TAKEAWAYS],
        provider=provider,
        model=model,
    )


def _clean(value: str) -> str:
    """Strip markdown bold markers and extra whitespace."""
    return re.sub(r"\s+", " ", value.replace("**", "")).strip()
