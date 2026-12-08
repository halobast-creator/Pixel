import random
from pathlib import Path

import pytest


@pytest.fixture
def evaluator(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments import evaluate_drafting
    return evaluate_drafting


def test_simulation_hides_future_and_accepts_only_full_multi_character_suggestions(evaluator):
    before = "z" * 8300
    text = before + "abcde" + "fg"
    case = evaluator.Window("literary", "book", text, len(before) - 32, 5)
    expected_calls = [(8300, "a?"), (8301, "bcd"), (8304, "efg")]

    def predict(prefix):
        end, offer = expected_calls.pop(0)
        assert prefix == text[end - 8192:end]
        return offer

    counts = evaluator.simulate(case, predict)
    assert not expected_calls
    assert (counts["characters"], counts["typed_characters"], counts["accepted_tabs"],
            counts["suggestions_shown"]) == (5, 2, 1, 3)
    summary = evaluator.summarize([counts])
    assert summary["saving_rate"] == 2 / 5
    assert summary["acceptance_rate"] == 1 / 3
    for offer in ("", "a"):
        counts = evaluator.simulate(case, lambda _: offer)
        assert counts["typed_characters"] == 5 and counts["accepted_tabs"] == 0
        assert counts["suggestions_shown"] == (5 if offer else 0)


def test_windows_exclude_previous_evaluations_and_copied_passages(evaluator):
    rng = random.Random(3512)

    def text(n):
        return "".join(chr(rng.randrange(0x4e00, 0x7000)) for _ in range(n))

    book, copied = text(5000), text(64)
    prior = dict(work="book", start=2000, prompt=book[2000:2032], expected=book[2032:2040])
    clean = {f"new-{i}": text(70) for i in range(32)}
    sentences = dict(clean, used=text(80), overlap=text(12) + copied + text(10))
    works = dict(train={"train": copied}, dev={}, test={"book": book, "short": text(8 * 96)})
    args = (works, sentences, {"cases": [prior]}, {"cases": [{"sent_id": "used"}]})
    all_cases = evaluator.select_windows(*args)
    web = [w for w in all_cases if w.domain == "web"]
    literary = sorted((w for w in all_cases if w.source_id == "book"), key=lambda w: w.start)
    short = [w for w in all_cases if w.source_id == "short"]
    assert all_cases == evaluator.select_windows(*args)
    assert {w.source_id for w in web} == clean.keys()
    assert all(w.start == 0 and w.length == 32 for w in web)
    assert len(literary) == 8 and all(w.length == 80 for w in literary)
    assert len(short) == 8 and all(w.length == 64 for w in short)
    assert all(w.start + 112 <= 2000 or w.start >= 2040 for w in literary)
    assert all(a.start + 112 <= b.start for a, b in zip(literary, literary[1:]))
