import pytest

from tests.conftest import GOOD_REPLY, FakeProvider
from text_summarizer.parser import ParseError
from text_summarizer.summarizer import MAX_INPUT_CHARS, summarize


def test_summarize_returns_three_takeaways(fake_provider):
    result = summarize("Some article.", fake_provider)
    assert len(result.takeaways) == 3
    assert result.provider == "fake"
    assert len(fake_provider.calls) == 1


def test_retries_once_on_bad_format():
    provider = FakeProvider(["not the right format", GOOD_REPLY])
    result = summarize("text", provider)
    assert len(provider.calls) == 2
    assert len(result.takeaways) == 3


def test_raises_after_retries_exhausted():
    provider = FakeProvider(["bad"])
    with pytest.raises(ParseError):
        summarize("text", provider, retries=1)
    assert len(provider.calls) == 2


@pytest.mark.parametrize("text", ["", "   \n  "])
def test_empty_input_rejected(fake_provider, text):
    with pytest.raises(ValueError, match="no text"):
        summarize(text, fake_provider)
    assert fake_provider.calls == []


def test_too_long_input_rejected(fake_provider):
    with pytest.raises(ValueError, match="limit"):
        summarize("a" * (MAX_INPUT_CHARS + 1), fake_provider)
