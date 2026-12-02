"""AI providers. Each one turns chat messages into a text reply."""

from __future__ import annotations

from text_summarizer.providers.base import Provider, ProviderError
from text_summarizer.providers.huggingface import HuggingFaceProvider
from text_summarizer.providers.local import LocalProvider
from text_summarizer.providers.openai_provider import OpenAIProvider

PROVIDERS: dict[str, type[Provider]] = {
    HuggingFaceProvider.name: HuggingFaceProvider,
    LocalProvider.name: LocalProvider,
    OpenAIProvider.name: OpenAIProvider,
}

DEFAULT_PROVIDER = HuggingFaceProvider.name


def get_provider(name: str, model: str | None = None) -> Provider:
    """Create a provider by name, reading its API key from the environment."""
    try:
        provider_cls = PROVIDERS[name]
    except KeyError:
        choices = ", ".join(sorted(PROVIDERS))
        raise ProviderError(f"Unknown provider '{name}'. Choose one of: {choices}.") from None
    return provider_cls.from_env(model=model)


__all__ = [
    "DEFAULT_PROVIDER",
    "PROVIDERS",
    "HuggingFaceProvider",
    "LocalProvider",
    "OpenAIProvider",
    "Provider",
    "ProviderError",
    "get_provider",
]
