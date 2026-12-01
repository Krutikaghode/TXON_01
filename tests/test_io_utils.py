import io
import json

import pytest

from text_summarizer.io_utils import (
    format_markdown,
    format_text,
    read_console,
    read_text_file,
    write_output,
)
from text_summarizer.models import Summary

SAMPLE = Summary(summary="A summary.", takeaways=["one", "two", "three"], provider="p", model="m")


class FakeTTY(io.StringIO):
    def isatty(self):
        return True


def test_read_text_file(tmp_path):
    path = tmp_path / "article.txt"
    path.write_text("hello", encoding="utf-8")
    assert read_text_file(path) == "hello"


def test_read_text_file_rejects_other_extensions(tmp_path):
    path = tmp_path / "article.pdf"
    path.write_text("x")
    with pytest.raises(ValueError, match=".txt"):
        read_text_file(path)


def test_read_text_file_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_text_file(tmp_path / "missing.txt")


def test_read_console_piped():
    assert read_console(io.StringIO("line 1\n\nline 2\n")) == "line 1\n\nline 2\n"


def test_read_console_interactive_stops_at_blank_line():
    stdin = FakeTTY("first\nsecond\n\nignored\n")
    prompt = io.StringIO()
    assert read_console(stdin, prompt) == "first\nsecond"
    assert "Paste or type" in prompt.getvalue()


def test_format_text():
    out = format_text(SAMPLE)
    assert "SUMMARY" in out and "A summary." in out
    assert out.count("•") == 3


def test_format_markdown():
    out = format_markdown(SAMPLE)
    assert "## Key takeaways" in out
    assert "- one\n- two\n- three" in out


@pytest.mark.parametrize("name", ["out.txt", "out.md", "nested/dir/out.json"])
def test_write_output(tmp_path, name):
    path = write_output(SAMPLE, tmp_path / name)
    content = path.read_text(encoding="utf-8")
    if name.endswith(".json"):
        assert json.loads(content)["takeaways"] == ["one", "two", "three"]
    else:
        assert "A summary." in content
