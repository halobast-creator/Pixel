from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def compact(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples" / "gguf"))
    import compact_context
    return compact_context


def _message(role, text, **fields):
    return {"role": role, "content": text, **fields}


def _count(body):
    cost = 10 + len(str(body.get("tools", "")))
    for message in body["messages"]:
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content)
        cost += 3 + len(content or "") + len(str(message.get("tool_calls", "")))
    return cost


def _unused(*args):
    pytest.fail("The summarizer should not run")


@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
def test_exact_fit_passes_through_without_summarizing(compact, field):
    body = {"messages": [_message("system", "rules"), _message("user", "question")],
            field: 32, "stream": True, "response_format": {"type": "json_object"}}
    size = _count(body)
    result, meta = compact.prepare_chat(body, _count, _unused, context_size=size + 32)
    assert result is body
    assert meta == {"reserved_tokens": 32, "compressed": False, "original_tokens": size, "final_tokens": size}


def test_summary_preserves_controls_recent_turns_and_options(compact):
    original = [_message("system", "rules"), _message("user", "old question" * 100),
                _message("assistant", None, tool_calls=[{"id": "abc", "type": "function"}]),
                _message("tool", "old result: F-555", tool_call_id="abc"),
                _message("assistant", "I have recorded it"), _message("developer", "role policy"),
                _message("user", "recent question"), _message("assistant", "recent answer"),
                _message("user", "latest question")]
    body = {"messages": original, "tools": ["function"], "stream": True, "max_tokens": 30,
            "max_completion_tokens": 50}
    before = deepcopy(body)
    sources = []

    def summarize(text, budget):
        sources.append(text)
        return "F-555"

    result, meta = compact.prepare_chat(body, _count, summarize, 320)
    assert body == before
    assert result["messages"][:2] == [original[0], original[5]]
    assert result["messages"][-3:] == original[-3:]
    assert result["tools"] == body["tools"] and result["stream"]
    assert len(sources) == 1 and "old result: F-555" in sources[0] and "abc" in sources[0]
    assert "recent question" not in sources[0] and "role policy" not in sources[0]
    assert not any(m.get("tool_call_id") or m.get("tool_calls") for m in result["messages"])
    assert meta["compressed"] and meta["final_tokens"] == _count(result) <= 320 - 50


@pytest.mark.parametrize("parts", [False, True])
def test_single_document_summarizes_middle_preserving_both_edges(compact, parts):
    source = "HEADER #123\n" + "file contents " * 600 + "\nWhich number is in the header?"
    content = [{"type": "text", "text": source}] if parts else source
    body = {"messages": [_message("user", content)], "max_tokens": 32}
    seen = []

    def summarize(text, budget):
        seen.append(text)
        return "Records."

    result, meta = compact.prepare_chat(body, _count, summarize, context_size=500)
    text = result["messages"][0]["content"]
    if parts:
        assert text[0]["type"] == "text"
        text = text[0]["text"]
    assert text.startswith("HEADER #123\n") and text.endswith("Which number is in the header?")
    assert len(seen) == 1 and seen[0] in source
    assert "HEADER" not in seen[0] and "Which" not in seen[0]
    assert "Records." in text and meta["final_tokens"] + meta["reserved_tokens"] < 500


def test_long_tool_result_keeps_its_id_and_the_active_question(compact):
    body = {"messages": [_message("user", "find the reference"),
                         _message("assistant", None, tool_calls=[{"id": "x"}]),
                         _message("tool", "TOP\n" + "log" * 1000 + "\nBOTTOM", tool_call_id="x")]}
    result, meta = compact.prepare_chat(body, _count, lambda text, n: "log notes", 450, 80)
    assert result["messages"][:2] == body["messages"][:2]
    reply = result["messages"][2]
    assert reply["role"] == "tool" and reply["tool_call_id"] == "x"
    assert reply["content"].startswith("TOP") and reply["content"].endswith("BOTTOM")
    assert meta["final_tokens"] <= 370


def test_boundary_retokenization_retries_with_all_newly_removed_text(compact):
    body = {"messages": [_message("user", "0123456789" * 300)]}
    middles = []

    def summarize(text, budget):
        middles.append(text)
        return "S" * budget

    def count(body):
        # Simulate a longer re-tokenization at the joins when actual summary text is present.
        content = body["messages"][-1]["content"]
        extra = 12 if "[Summary of the middle]\nS" in content else 0
        return _count(body) + extra

    result, meta = compact.prepare_chat(body, count, summarize, context_size=256, default_reserve=16)
    assert len(middles) == 2 and len(middles[1]) > len(middles[0])
    assert middles[0] in middles[1] and middles[1] in body["messages"][0]["content"]
    assert count(result) == meta["final_tokens"] <= 240


def test_protected_content_and_output_only_overflow_fail_explicitly(compact):
    body = {"messages": [_message("developer", "a" * 400), _message("user", "b" * 500)], "max_tokens": 30}
    with pytest.raises(compact.CompactError, match="Protected instructions"):
        compact.prepare_chat(body, _count, _unused, 100)
    body["max_tokens"] = 100
    with pytest.raises(compact.CompactError, match="no room"):
        compact.prepare_chat(body, _count, _unused, 100)
    body["max_tokens"] = True
    with pytest.raises(compact.CompactError, match="positive integer") as err:
        compact.prepare_chat(body, _count, _unused, 100)
    assert err.value.code == "invalid_request_error"


def test_empty_local_summary_is_an_explicit_error(compact):
    body = {"messages": [_message("user", "top" + "middle" * 200 + "end")]}
    with pytest.raises(compact.CompactError, match="no text"):
        compact.prepare_chat(body, _count, lambda data, budget: "", context_size=320, default_reserve=32)
