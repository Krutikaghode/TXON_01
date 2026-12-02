"""Run a Hugging Face summarization model on your own machine.

No token, no account and no cost. The model is downloaded once (about 1.6 GB for
facebook/bart-large-cnn) into the Hugging Face cache and then works offline.

Summarization models such as BART do not follow chat prompts, so this provider
builds the three takeaways itself: it summarizes the whole text for the summary,
then splits the text into three parts and summarizes each part into one takeaway.
"""

from __future__ import annotations

import logging
import re
import sys
import warnings
from typing import Any

from text_summarizer.providers.base import Provider, ProviderError

INSTALL_HINT = 'Local mode needs extra packages. Install them with: pip install -e ".[local]"'

# Matches the block that prompts.USER_PROMPT_TEMPLATE puts the article in.
_TEXT_RE = re.compile(r"<text>\n(.*)\n</text>\s*$", re.DOTALL)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(\[])")

# Parts shorter than this are used as they are instead of being summarized,
# because summarizing a sentence or two tends to invent details.
MIN_WORDS_TO_SUMMARIZE = 30
NUM_TAKEAWAYS = 3
# A takeaway is treated as a repeat when this share of its key words already
# appears in a summary sentence or in another takeaway.
MAX_OVERLAP = 0.6

_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "which",
        "while",
        "with",
        "will",
    ]
)


class LocalProvider(Provider):
    name = "local"
    model_env = "LOCAL_MODEL"
    default_model = "facebook/bart-large-cnn"
    requires_api_key = False
    retry_on_bad_format = False

    def __init__(self, api_key: str = "", model: str | None = None, timeout: float = 60.0) -> None:
        super().__init__(api_key, model, timeout)
        self._tokenizer: Any = None
        self._model: Any = None
        self._device = "cpu"

    def complete(
        self, messages: list[dict[str, str]], temperature: float = 0.2, max_tokens: int = 400
    ) -> str:
        text = _extract_text(messages)
        summary = self._generate(text, max_length=90, min_length=20)
        takeaways = pick_takeaways(
            part_candidates=self._part_candidates(text),
            fallback=split_sentences(text),
            avoid=split_sentences(summary),
        )
        bullets = "\n".join(f"- {item}" for item in takeaways)
        return f"SUMMARY: {summary}\nTAKEAWAYS:\n{bullets}"

    def _part_candidates(self, text: str) -> list[list[str]]:
        """For each of the three parts of the text, the sentences that could become its takeaway."""
        candidates: list[list[str]] = []
        for part in split_into_parts(split_sentences(text), NUM_TAKEAWAYS):
            if len(part.split()) < MIN_WORDS_TO_SUMMARIZE:
                candidates.append(split_sentences(part))
            else:
                generated = split_sentences(self._generate(part, max_length=50, min_length=10))
                candidates.append(generated + split_sentences(part))
        return candidates

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            from transformers.utils import logging as hf_logging
        except ImportError as exc:
            raise ProviderError(INSTALL_HINT) from exc

        # transformers warns about generation settings stored in the model config
        # (for example forced_bos_token_id) and about length settings. They are harmless
        # for this use, so only show them with --verbose.
        if not logging.getLogger("text_summarizer").isEnabledFor(logging.DEBUG):
            hf_logging.set_verbosity_error()

        if torch.cuda.is_available():
            self._device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            self._device = "mps"  # Apple Silicon GPU

        print(
            f"Loading local model {self.model} on {self._device}. "
            "The first run downloads it, which can take a few minutes.",
            file=sys.stderr,
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._tokenizer = AutoTokenizer.from_pretrained(self.model)
                self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model).to(self._device)
        except Exception as exc:
            raise ProviderError(
                f"Could not load local model '{self.model}': {exc}\n\n"
                "Hint: the first run needs internet to download the model. Use a summarization "
                "model such as facebook/bart-large-cnn or sshleifer/distilbart-cnn-12-6 "
                "(set LOCAL_MODEL or pass -m)."
            ) from exc
        self._model.eval()

    def _generate(self, text: str, max_length: int, min_length: int) -> str:
        self._load()
        import torch

        try:
            inputs = self._tokenizer(
                text,
                truncation=True,
                max_length=self._max_input_tokens(),
                return_tensors="pt",
            ).to(self._device)
            with torch.no_grad(), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                output = self._model.generate(
                    **inputs,
                    num_beams=4,
                    max_length=max_length,
                    min_length=min_length,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )
        except Exception as exc:
            raise ProviderError(f"Local model failed to summarize the text: {exc}") from exc
        return " ".join(self._tokenizer.decode(output[0], skip_special_tokens=True).split())

    def _max_input_tokens(self) -> int:
        limit = getattr(self._tokenizer, "model_max_length", 1024)
        # Some tokenizers report a huge placeholder value when no limit is set.
        return limit if 0 < limit <= 16_384 else 1024


def _extract_text(messages: list[dict[str, str]]) -> str:
    user_content = next(
        (m["content"] for m in reversed(messages) if m.get("role") == "user"),
        "",
    )
    match = _TEXT_RE.search(user_content)
    return (match.group(1) if match else user_content).strip()


def split_sentences(text: str) -> list[str]:
    text = " ".join(text.split())
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]


def split_into_parts(sentences: list[str], parts: int) -> list[str]:
    """Split sentences into up to ``parts`` groups of roughly equal word count, in order."""
    if len(sentences) <= parts:
        return sentences
    total_words = sum(len(s.split()) for s in sentences)
    target = total_words / parts
    groups: list[list[str]] = [[]]
    words_so_far = 0
    for index, sentence in enumerate(sentences):
        remaining_sentences = len(sentences) - index
        remaining_groups = parts - len(groups)
        boundary = words_so_far >= target * len(groups)
        if groups[-1] and remaining_groups > 0 and (boundary or remaining_sentences <= remaining_groups):
            groups.append([])
        groups[-1].append(sentence)
        words_so_far += len(sentence.split())
    return [" ".join(group) for group in groups]


def _key_words(sentence: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", sentence.lower())
    return {w for w in words if w not in _STOPWORDS and len(w) > 1}


def overlap(a: str, b: str) -> float:
    """Share of the shorter sentence's key words that also appear in the other one."""
    words_a, words_b = _key_words(a), _key_words(b)
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / min(len(words_a), len(words_b))


def _max_overlap(sentence: str, others: list[str]) -> float:
    return max((overlap(sentence, other) for other in others), default=0.0)


def pick_takeaways(part_candidates: list[list[str]], fallback: list[str], avoid: list[str]) -> list[str]:
    """Choose three takeaways that don't repeat the summary or each other.

    Each part contributes its first candidate that is not a repeat. If that leaves
    fewer than three, sentences from the article fill the gap, and as a last resort
    the least repetitive remaining candidates are used.
    """
    chosen: list[str] = []

    def is_new(sentence: str) -> bool:
        return _max_overlap(sentence, avoid + chosen) < MAX_OVERLAP

    for candidates in part_candidates:
        if len(chosen) >= NUM_TAKEAWAYS:
            break
        for sentence in candidates:
            if is_new(sentence):
                chosen.append(sentence)
                break

    for sentence in fallback:
        if len(chosen) >= NUM_TAKEAWAYS:
            break
        if is_new(sentence):
            chosen.append(sentence)

    if len(chosen) < NUM_TAKEAWAYS:
        leftovers = [s for group in part_candidates for s in group] + fallback
        leftovers = list(dict.fromkeys(s for s in leftovers if s not in chosen))
        leftovers.sort(key=lambda s: _max_overlap(s, avoid + chosen))
        chosen.extend(leftovers[: NUM_TAKEAWAYS - len(chosen)])

    return chosen
