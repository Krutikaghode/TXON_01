from __future__ import annotations

from text_summarizer.providers.base import Provider, ProviderError


class HuggingFaceProvider(Provider):
    """Uses the Hugging Face Inference API, which has a free tier."""

    name = "huggingface"
    api_key_env = "HF_TOKEN"
    model_env = "HF_MODEL"
    default_model = "Qwen/Qwen2.5-7B-Instruct"

    def __init__(self, api_key: str, model: str | None = None, timeout: float = 60.0) -> None:
        super().__init__(api_key, model, timeout)
        from huggingface_hub import InferenceClient

        self._client = InferenceClient(model=self.model, token=self.api_key, timeout=self.timeout)

    def complete(
        self, messages: list[dict[str, str]], temperature: float = 0.2, max_tokens: int = 400
    ) -> str:
        try:
            response = self._client.chat_completion(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as exc:  # huggingface_hub raises several unrelated error types
            raise ProviderError(f"Hugging Face request failed: {exc}") from exc

        content = response.choices[0].message.content if response.choices else None
        if not content:
            raise ProviderError("Hugging Face returned an empty response.")
        return content
