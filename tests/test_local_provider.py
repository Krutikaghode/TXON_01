import sys

import pytest

from text_summarizer.parser import parse_response
from text_summarizer.prompts import build_messages
from text_summarizer.providers import LocalProvider, ProviderError, get_provider
from text_summarizer.providers.local import overlap, pick_takeaways, split_into_parts, split_sentences
from text_summarizer.summarizer import summarize

ARTICLE = (
    "Electric vehicle sales kept growing last year, but the pace slowed in several large markets. "
    "Analysts point to higher interest rates, the end of some purchase subsidies, and buyers waiting "
    "for cheaper models. Battery prices fell for the second year in a row, which lets manufacturers "
    "cut prices on entry-level cars. Charging networks also expanded, with the number of public fast "
    "chargers rising by roughly a third. Industry groups say the next stage of growth depends on "
    "affordable models and on reliable charging along highways. Several manufacturers have announced "
    "smaller, lower-cost models for the next two years."
)


@pytest.fixture
def local(monkeypatch):
    provider = LocalProvider()
    calls = []

    outputs = iter(
        [
            "Sales of electric cars slowed in large markets. Interest rates rose.",
            "Rates and subsidy cuts held buyers back.",
            "Cheaper batteries cut entry-level prices.",
            "Highway charging matters for growth.",
        ]
    )

    def fake_generate(text, max_length, min_length):
        calls.append(text)
        return next(outputs)

    monkeypatch.setattr(provider, "_generate", fake_generate)
    provider.calls = calls
    return provider


def test_no_token_needed():
    provider = get_provider("local")
    assert isinstance(provider, LocalProvider)
    assert provider.model == "facebook/bart-large-cnn"


def test_model_from_env_and_flag(monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL", "sshleifer/distilbart-cnn-12-6")
    assert get_provider("local").model == "sshleifer/distilbart-cnn-12-6"
    assert get_provider("local", model="my/model").model == "my/model"


def test_complete_returns_parseable_reply_with_three_takeaways(local):
    raw = local.complete(build_messages(ARTICLE))
    result = parse_response(raw)
    assert result.summary.startswith("Sales of electric cars slowed")
    assert result.takeaways == [
        "Rates and subsidy cuts held buyers back.",
        "Cheaper batteries cut entry-level prices.",
        "Highway charging matters for growth.",
    ]
    # The whole article is summarized once, then each part that is long enough.
    assert local.calls[0] == ARTICLE
    assert all(part in ARTICLE for part in local.calls[1:])


def test_short_text_uses_sentences_directly(local):
    text = "First fact here. Second fact here. Third fact here."
    result = parse_response(local.complete(build_messages(text)))
    assert result.takeaways == ["First fact here.", "Second fact here.", "Third fact here."]
    assert local.calls == [text]


def test_duplicates_are_topped_up_from_article(monkeypatch):
    provider = LocalProvider()
    monkeypatch.setattr(provider, "_generate", lambda text, **kwargs: "Same output every time.")
    result = parse_response(provider.complete(build_messages(ARTICLE)))
    assert len(result.takeaways) == 3
    assert len(set(result.takeaways)) == 3


def test_summarize_does_not_retry_local_model(monkeypatch):
    provider = LocalProvider()
    calls = []
    monkeypatch.setattr(provider, "complete", lambda messages: calls.append(1) or "bad")
    with pytest.raises(ValueError):
        summarize("Some text.", provider, retries=3)
    assert len(calls) == 1


def test_missing_packages_give_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)
    provider = LocalProvider()
    with pytest.raises(ProviderError, match=r"pip install -e \"\.\[local\]\""):
        provider.complete(build_messages(ARTICLE))


def test_split_sentences():
    assert split_sentences("One. Two!  Three?\nFour") == ["One.", "Two!", "Three?", "Four"]
    assert split_sentences("It costs 3.5 dollars. Next.") == ["It costs 3.5 dollars.", "Next."]


def test_split_into_parts_keeps_order_and_count():
    sentences = split_sentences(ARTICLE)
    parts = split_into_parts(sentences, 3)
    assert len(parts) == 3
    assert " ".join(parts) == " ".join(sentences)
    assert split_into_parts(["a.", "b."], 3) == ["a.", "b."]


def test_takeaway_repeating_the_summary_is_replaced():
    # From a real run: the third takeaway repeated a sentence of the summary.
    summary = [
        "EV sales grew more slowly last year.",
        "Battery prices fell for the second year in a row.",
    ]
    parts = [
        ["Higher interest rates and fewer subsidies slowed sales."],
        ["Public fast chargers rose by roughly a third."],
        [
            "Battery prices fell for the second year in a row, cutting car prices.",
            "Makers plan cheaper models.",
        ],
    ]
    result = pick_takeaways(parts, fallback=[], avoid=summary)
    assert result == [
        "Higher interest rates and fewer subsidies slowed sales.",
        "Public fast chargers rose by roughly a third.",
        "Makers plan cheaper models.",
    ]


def test_takeaways_do_not_repeat_each_other():
    parts = [["Charging networks expanded quickly."], ["Charging networks expanded very quickly."], []]
    fallback = ["Battery prices fell.", "Governments back charging."]
    result = pick_takeaways(parts, fallback=fallback, avoid=[])
    assert result == [
        "Charging networks expanded quickly.",
        "Battery prices fell.",
        "Governments back charging.",
    ]


def test_last_resort_still_returns_three():
    parts = [["Prices fell."], ["Prices fell sharply."], ["Prices fell a lot."]]
    result = pick_takeaways(parts, fallback=[], avoid=["Prices fell."])
    assert len(result) == 3
    assert len(set(result)) == 3


def test_overlap():
    assert overlap("Battery prices fell again.", "battery prices fell again") == 1.0
    assert overlap("Battery prices fell.", "Charging networks grew.") == 0.0
    assert overlap("", "anything") == 0.0
