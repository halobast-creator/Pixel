from pathlib import Path

import pytest


@pytest.fixture
def evaluator(monkeypatch):
    # Research scripts live in the checkout and are not part of the installed wheel.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments import evaluate_prose
    return evaluate_prose


def test_cases_balance_works_and_exclude_training_and_dev(evaluator):
    # Consecutive code points make the offset of every synthetic passage unique.
    text = "".join(chr(0x4E00 + n) for n in range(7000))
    works = {"short": text[:2300], "long": text[2300:]}
    train = [text[:300]]
    excluded = [text[600:632]]
    rows, available = evaluator.sample_cases(works, train, "test", 64, excluded)
    assert rows == evaluator.sample_cases(works, train, "test", 64, excluded)[0]
    assert len({r["prompt"] for r in rows}) == len(rows)
    for row in rows:
        assert row["prompt"] not in excluded
        assert row["prompt"] + row["expected"] not in train[0]
    for work in works:
        starts = sorted(r["start"] for r in rows if r["work"] == work)
        assert len(starts) == min(available.values())
        assert all(b - a >= 40 for a, b in zip(starts, starts[1:]))
    with pytest.raises(ValueError, match="24"):
        evaluator.sample_cases({"short": text[:200]}, train, "test", 64)


def test_prefix_metrics_and_weight_ties(evaluator):
    expected = "あいうえおかきく"
    guesses = ["あい別", expected, "", "あいう"]
    rows = [dict(expected=expected, predictions={"guess": g}) for g in guesses]
    scores = evaluator.summarize(rows, "guess")
    assert scores["correct"] == {"1": 3, "3": 2, "8": 1}
    assert scores["mean_prefix_chars"] == 13 / 4
    assert evaluator.matched_prefix(expected, "") == 0
    assert evaluator.best_weight({0.5: scores, 0.25: scores, 0.1: scores}) == 0.1
