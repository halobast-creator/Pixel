from collections import Counter
from pathlib import Path
import random

import pytest


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments import benchmark_inference
    return benchmark_inference


def test_natural_prompts_preserve_source_and_cover_phase_and_length(benchmark):
    rng = random.Random(1009)
    text = "".join(rng.choices("あいうえおかきくけこ01", k=4000))
    rows = [dict(work="book", start=i, prompt=text[i:i + 32]) for i in range(150, 3800, 50)]
    cases = benchmark.select_prompts(rows, {"book": text}, 48)
    assert len(cases) == len({c["dev_index"] for c in cases}) == 24
    assert len({c["input_sha256"] for c in cases}) == 24
    for case in cases:
        excerpt = text[case["start"]:case["end"]].encode()
        assert len(excerpt) % 3 == case["phase"]
        assert benchmark.sha(excerpt) == case["input_sha256"]
        row_start = rows[case["dev_index"]]["start"]
        assert row_start < case["end"] <= row_start + 32
    for bucket in benchmark.BUCKETS:
        assert Counter(c["phase"] for c in cases if c["bucket"] == bucket) == {0: 3, 1: 3, 2: 2}


def test_timing_order_and_aggregate_throughput(benchmark):
    calls = []

    def fake(backend):
        calls.append(backend)
        return b"same"

    trials = benchmark.timed_trials(fake, benchmark.sha, 0, benchmark.RAW_BACKENDS)
    assert calls[:3] == list(benchmark.RAW_BACKENDS)
    for i, trial in enumerate(trials):
        trial["elapsed_ns"] = (1 + i // 3) * 1_000_000
    assert [o["backend"] for o in trials[::3]] == list(benchmark.RAW_BACKENDS)
    result = benchmark.stats([{"trials": trials, "units": 4}], "pixels", benchmark.RAW_BACKENDS)
    assert result["identical_cases"] == 1
    assert result["reference"]["pixels_per_second"] == 2_000
    assert result["auto"]["p50_ms"] == 2
    assert result["optimized"]["p95_ms"] == pytest.approx(2.9)
    trials[0]["output_sha256"] = "different"
    assert benchmark.stats([{"trials": trials, "units": 4}], "pixels", benchmark.RAW_BACKENDS)["identical_cases"] == 0
