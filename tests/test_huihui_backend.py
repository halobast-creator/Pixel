from pathlib import Path

import pytest


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples" / "gguf"))
    from huihui_backend import Backend
    return Backend(8080)


def test_count_uses_the_native_chat_request_including_tools(backend, monkeypatch):
    body = {"messages": [{"role": "user", "content": "A"}], "tools": [{"type": "function"}]}
    seen = []

    def fake(path, received):
        seen.append((path, received))
        return {"input_tokens": 17}

    monkeypatch.setattr(backend, "_json", fake)
    assert backend.count_chat(body) == 17
    assert seen == [("/v1/chat/completions/input_tokens", body)]


def test_chunked_summarization_covers_every_character_in_order(backend, monkeypatch):
    text = "\n".join(f"{idx:02} 件目を確認した。" for idx in range(48))
    calls = []
    monkeypatch.setattr(backend, "context_size", lambda: 96)
    monkeypatch.setattr(backend, "count_chat", lambda body: 10 + len(body["messages"][-1]["content"]))

    def summarize(part, limit):
        calls.append(part)
        assert 10 + len(part) + limit < 96
        return "済"

    monkeypatch.setattr(backend, "_summarize_one", summarize)
    assert backend.summarize(text, 12) == "済"
    assert len(calls) > 2
    assert "".join(calls[:-1]) == text


def test_duplicate_lines_are_counted_before_real_summary(backend):
    from huihui_backend import fold_repeated_lines
    assert fold_repeated_lines("番号 A-12\n同じ記録\n同じ記録\n同じ記録\n最後") == (
        "番号 A-12\n同じ記録\n[previous line repeated 2 additional times]\n最後"
    )
