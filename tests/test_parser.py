import pytest

from tests.conftest import GOOD_REPLY
from text_summarizer.parser import ParseError, parse_response


def test_parses_expected_format():
    result = parse_response(GOOD_REPLY, provider="p", model="m")
    assert result.summary.startswith("EV sales grew")
    assert len(result.takeaways) == 3
    assert result.takeaways[0].startswith("Higher interest rates")
    assert (result.provider, result.model) == ("p", "m")


def test_handles_markdown_and_numbered_bullets():
    raw = """**Summary:** A short summary.

**Key Takeaways:**
1. First point.
2) Second point.
* Third point."""
    result = parse_response(raw)
    assert result.summary == "A short summary."
    assert result.takeaways == ["First point.", "Second point.", "Third point."]


def test_joins_wrapped_bullet_lines():
    raw = """SUMMARY: Text.
TAKEAWAYS:
- First point that
  wraps onto a second line.
- Second.
- Third."""
    result = parse_response(raw)
    assert result.takeaways[0] == "First point that wraps onto a second line."


def test_summary_without_label():
    raw = "Plain summary line.\n- a\n- b\n- c"
    result = parse_response(raw)
    assert result.summary == "Plain summary line."
    assert result.takeaways == ["a", "b", "c"]


def test_extra_takeaways_are_trimmed_to_three():
    raw = "SUMMARY: s\nTAKEAWAYS:\n- a\n- b\n- c\n- d"
    assert parse_response(raw).takeaways == ["a", "b", "c"]


@pytest.mark.parametrize(
    "raw",
    ["", "   ", "SUMMARY: s\nTAKEAWAYS:\n- a\n- b", "TAKEAWAYS:\n- a\n- b\n- c"],
)
def test_invalid_replies_raise(raw):
    with pytest.raises(ParseError):
        parse_response(raw)
