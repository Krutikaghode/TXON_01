from text_summarizer.prompts import SYSTEM_PROMPT, build_messages


def test_build_messages_has_system_and_user_roles():
    messages = build_messages("  Some article text.  ")
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert "<text>\nSome article text.\n</text>" in messages[1]["content"]


def test_system_prompt_asks_for_three_takeaways():
    assert "exactly 3 takeaways" in SYSTEM_PROMPT
    assert "SUMMARY:" in SYSTEM_PROMPT and "TAKEAWAYS:" in SYSTEM_PROMPT
