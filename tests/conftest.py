from __future__ import annotations

import pytest

from text_summarizer.providers.base import Provider

GOOD_REPLY = """SUMMARY: EV sales grew more slowly while battery prices and charging improved.
TAKEAWAYS:
- Higher interest rates and ending subsidies slowed EV sales growth.
- Falling battery prices let makers cut prices on entry-level cars.
- Future growth depends on cheaper models and reliable highway charging."""


class FakeProvider(Provider):
    """Provider that returns canned replies instead of calling an API."""

    name = "fake"
    api_key_env = "FAKE_KEY"
    default_model = "fake-model"

    def __init__(self, replies: list[str] | None = None) -> None:
        super().__init__(api_key="test-key")
        self.replies = list(replies or [GOOD_REPLY])
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages, temperature=0.2, max_tokens=400):
        self.calls.append(messages)
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


@pytest.fixture
def fake_provider() -> FakeProvider:
    return FakeProvider()


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("HF_TOKEN", "HF_MODEL", "OPENAI_API_KEY", "OPENAI_MODEL"):
        monkeypatch.delenv(var, raising=False)
