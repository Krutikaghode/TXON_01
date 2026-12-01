import json

import pytest

from tests.conftest import FakeProvider
from text_summarizer import cli


@pytest.fixture
def fake(monkeypatch):
    provider = FakeProvider()
    calls = {}

    def fake_get_provider(name, model=None):
        calls["name"], calls["model"] = name, model
        return provider

    monkeypatch.setattr(cli, "get_provider", fake_get_provider)
    monkeypatch.setattr(cli, "_load_dotenv", lambda: None)
    provider.calls_args = calls
    return provider


def test_text_argument_prints_summary(fake, capsys):
    assert cli.main(["--text", "Some article."]) == 0
    out = capsys.readouterr().out
    assert "KEY TAKEAWAYS" in out
    assert out.count("•") == 3
    assert fake.calls_args == {"name": "huggingface", "model": None}


def test_file_input_and_provider_flag(fake, tmp_path, capsys):
    article = tmp_path / "a.txt"
    article.write_text("Article body.", encoding="utf-8")
    assert cli.main(["-f", str(article), "-p", "openai", "-m", "gpt-x"]) == 0
    assert fake.calls_args == {"name": "openai", "model": "gpt-x"}
    assert "Article body." in fake.calls[0][1]["content"]


def test_output_file_quiet(fake, tmp_path, capsys):
    out_file = tmp_path / "summary.json"
    assert cli.main(["-t", "text", "-o", str(out_file), "-q"]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Saved summary" in captured.err
    assert len(json.loads(out_file.read_text())["takeaways"]) == 3


def test_console_input(fake, monkeypatch, capsys):
    monkeypatch.setattr(cli, "read_console", lambda: "typed text")
    assert cli.main([]) == 0
    assert "typed text" in fake.calls[0][1]["content"]


def test_errors_return_exit_code_1(fake, tmp_path, capsys):
    assert cli.main(["-f", str(tmp_path / "missing.txt")]) == 1
    assert "Error:" in capsys.readouterr().err


def test_empty_text_is_an_error(fake, capsys):
    assert cli.main(["-t", "   "]) == 1
    assert "no text" in capsys.readouterr().err


def test_missing_key_is_reported(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_load_dotenv", lambda: None)
    assert cli.main(["-t", "hello"]) == 1
    assert "HF_TOKEN" in capsys.readouterr().err


def test_file_and_text_are_mutually_exclusive():
    with pytest.raises(SystemExit):
        cli.main(["-f", "a.txt", "-t", "b"])
