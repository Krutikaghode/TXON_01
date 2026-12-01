"""Reading input and writing output."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TextIO

from text_summarizer.models import Summary

ALLOWED_INPUT_SUFFIXES = {".txt"}


def read_text_file(path: str | Path) -> str:
    path = Path(path)
    if path.suffix.lower() not in ALLOWED_INPUT_SUFFIXES:
        raise ValueError(f"Input file must be a .txt file, got '{path.name}'.")
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    return path.read_text(encoding="utf-8")


def read_console(stdin: TextIO | None = None, prompt_out: TextIO | None = None) -> str:
    """Read text from the console.

    When stdin is piped, everything is read at once. When it is a terminal,
    the user types or pastes text and finishes with an empty line or Ctrl-D.
    """
    stdin = stdin or sys.stdin
    prompt_out = prompt_out or sys.stderr
    if not stdin.isatty():
        return stdin.read()

    print("Paste or type your text. Finish with an empty line (or Ctrl-D):", file=prompt_out)
    lines: list[str] = []
    for line in stdin:
        if not line.strip() and lines:
            break
        lines.append(line.rstrip("\n"))
    return "\n".join(lines)


def format_text(summary: Summary) -> str:
    """Human-readable output for the terminal or a .txt / .md file."""
    lines = ["SUMMARY", "-------", summary.summary, "", "KEY TAKEAWAYS", "-------------"]
    lines += [f"  • {item}" for item in summary.takeaways]
    if summary.provider:
        lines += ["", f"(provider: {summary.provider}, model: {summary.model})"]
    return "\n".join(lines) + "\n"


def format_markdown(summary: Summary) -> str:
    lines = ["## Summary", "", summary.summary, "", "## Key takeaways", ""]
    lines += [f"- {item}" for item in summary.takeaways]
    if summary.provider:
        lines += ["", f"_Provider: {summary.provider}, model: {summary.model}_"]
    return "\n".join(lines) + "\n"


def format_json(summary: Summary) -> str:
    return json.dumps(summary.to_dict(), indent=2, ensure_ascii=False) + "\n"


def write_output(summary: Summary, path: str | Path) -> Path:
    """Write the summary, picking the format from the file extension."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        content = format_json(summary)
    elif suffix == ".md":
        content = format_markdown(summary)
    else:
        content = format_text(summary)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path
