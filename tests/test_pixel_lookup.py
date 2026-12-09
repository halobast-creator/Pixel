from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

import pytest


ROOT = Path(__file__).resolve().parents[1]
LOOKUP = ROOT / "examples" / "gguf" / "pixel-lookup"


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.syspath_prepend(str(LOOKUP))
    import build_pixel_lookup
    return build_pixel_lookup


@pytest.fixture
def trace(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from experiments import trace_pixel_lookup
    return trace_pixel_lookup


def test_only_generated_followers_count_and_cursor_merges_skip_whole_example(builder):
    token_rows = [
        [1, 2, 3], [1, 2, 3, 4, 5],
        [7, 8], [7, 80, 4, 5],
        [9], [9, 3, 4],
        [5, 6, 7], [5, 6, 7],
    ]
    counts, skipped = builder.build_rows([None] * 4, token_rows)
    assert skipped == 1
    assert counts == {(2, 3): {4: 1}, (3, 4): {5: 1}, (9, 3): {4: 1}}


def test_native_cache_retains_only_repeated_strict_majorities(builder, trace, tmp_path):
    observations = {
        (50, 51): Counter({7: 2, 8: 2}),       # tie
        (40, 41): Counter({7: 2, 8: 1, 9: 1}), # exactly half
        (30, 31): Counter({7: 1}),             # observed once
        (20, 21): Counter({9: 2}),
        (10, 11): Counter({8: 2, 6: 1}),
    }
    raw, winners = builder.encode_cache(observations)
    assert winners == {(10, 11): 8, (20, 21): 9}
    assert raw == struct.pack("<16i", 10, 11, -1, -1, 2, 6, 1, 8, 2,
                              20, 21, -1, -1, 1, 9, 2)
    path = tmp_path / "cache.ngram"
    path.write_bytes(raw)
    assert trace.read_cache(path) == winners
    path.write_bytes(raw[:-1])
    with pytest.raises(ValueError, match="Truncated"):
        trace.read_cache(path)


def test_tokenization_refuses_special_text_and_changed_document_boundaries(builder, monkeypatch):
    with pytest.raises(ValueError, match="Special-token-like"):
        builder.tokenize_many(None, None, ["途中に<bos>があります"])

    def tokenize(exe, model, text, *, special):
        return {"<bos>": [2], "甲<bos>乙": [4, 2, 7], "甲": [4], "乙": [8]}[text]

    monkeypatch.setattr(builder, "tokenize", tokenize)
    with pytest.raises(ValueError, match="differs from literal"):
        builder.tokenize_many(None, None, ["甲", "乙"])


def test_shipped_table_and_manifest_match(trace):
    manifest = json.loads((LOOKUP / "pixel.manifest.json").read_bytes())
    data = (LOOKUP / "pixel.ngram").read_bytes()
    assert hashlib.sha256(data).hexdigest() == manifest["cache_sha256"]
    assert len(data) == manifest["cache_bytes"]
    assert len(trace.read_cache(LOOKUP / "pixel.ngram")) == manifest["stored_contexts"] > 0


def test_trace_distinguishes_accept_reject_and_unchecked_suffix(trace):
    lines = ["draft candidate: token=40", "draft candidate: token=41", "draft candidate: token=42",
             "called impl ngram-cache, hist size = 2, call_count = 1, gen = 3",
             "accepted  1/ 3 draft tokens"]
    cache = {(20, 30): 40, (30, 40): 41, (40, 41): 42}
    result = trace.analyze(lines, [10, 20], [30, 40, 100], cache)
    assert result["static_only_by_status"] == {"accepted": 1, "first_rejected": 1, "after_first_rejection": 1}
    with pytest.raises(ValueError, match="differs from emitted"):
        trace.analyze(lines, [10, 20], [30, 99, 100], cache)


def test_context_or_mtp_proposals_do_not_count_as_static(trace):
    lines = ["draft candidate: token=6",
             "called impl ngram-cache, hist size = 6, call_count = 1, gen = 1", "accepted 1/1 draft tokens",
             "called impl draft-mtp, hist size = 8, call_count = 2, gen = 1", "accepted 1/1 draft tokens",
             "called impl draft-mtp, hist size = 10, call_count = 3, gen = 1"]
    result = trace.analyze(lines, [1, 7, 8, 7, 9, 5], [7, 6, 2, 11, 9], {(5, 7): 6})
    assert result["static_only_candidates"] == 0
    assert result["all_ngram_candidates_in_verified_rounds"] == 1
    assert result["others"] == {"draft-mtp_verified_rounds": 1, "draft-mtp_accepted_tokens": 1}
    assert result["final_unverified_draft"] is True
