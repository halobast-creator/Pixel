import pytest

from experiments import evaluate_candidate_coverage as coverage
from pixel.prose import CharNGram


CHARS = "".join(chr(0x3041 + i) for i in range(33))


def overall(n, ngram_hits, hybrid_hits):
    return {k: {"n": n, "correct": {"1": hits}} for k, hits in (("ngram", ngram_hits), ("hybrid", hybrid_hits))}


def test_published_literary_predictions_and_all_rank_boundaries():
    ngram = CharNGram.train(CHARS, order=0)
    ranks = [1, 3, 4, 8, 9, 32, 33]
    rows = []
    for rank in ranks:
        expected = CHARS[rank-1] * 8
        hybrid = expected if rank in (1, 8) else CHARS[0] * 8
        rows.append({"prompt": str(rank).zfill(32), "expected": expected,
                     "predictions": {"ngram": CHARS[0] * 8, "hybrid": hybrid}})
    result = coverage.summarize_coverage(ngram, rows, overall(7, 1, 2))
    assert result == {"n": 7, "in_top_k": {"1": 1, "3": 2, "8": 4, "32": 6},
                      "hybrid": {"correct": 2, "in_top_32_but_not_selected": 4, "outside_top_32": 1}}
    rows[-1]["predictions"]["ngram"] = CHARS[1] * 8  # Still wrong on this case, but differs from the published token.
    with pytest.raises(ValueError, match="next-character prediction"):
        coverage.summarize_coverage(ngram, rows, overall(7, 1, 2))


def test_web_offsets_use_codepoints_and_reject_inconsistent_hits():
    ngram = CharNGram.train(CHARS, order=0)
    prefix = "🙂" * 32
    sentence = "始" + prefix + CHARS[-1] * 8
    case = {"sent_id": "s1", "start": 1, "matched_prefix_chars": {"ngram": 0, "hybrid": 0}}
    report = {"source_sentences": 1, "cases": [case]}

    def calculate():
        rows = coverage.web_windows(report, {"s1": sentence})
        return coverage.summarize_coverage(ngram, rows, overall(1, 0, 0))

    assert calculate()["hybrid"]["outside_top_32"] == 1
    case["matched_prefix_chars"]["hybrid"] = 1
    with pytest.raises(ValueError, match="outside its candidate set"):
        calculate()
    case["matched_prefix_chars"].update(ngram=1, hybrid=0)
    with pytest.raises(ValueError, match="top-1 differs"):
        calculate()
    case["start"] += 1
    with pytest.raises(ValueError, match="Incomplete"):
        calculate()


def test_bundled_protocol_and_report_checks():
    reports = coverage.EXAMPLE / "evaluation"
    lit, _ = coverage.read_report(reports / "literature.json")
    web, _ = coverage.read_report(reports / "web.json")
    dev, dev_hash = coverage.read_report(reports / "dev.json")
    bundle = coverage.EXAMPLE / "model"
    settings, _ = coverage.read_report(bundle / "settings.json")
    hashes = coverage.bundle_hashes(bundle)
    coverage.check_protocol(lit, web, dev, dev_hash, hashes, settings)
    with pytest.raises(ValueError, match="Model bundle"):
        coverage.check_protocol(lit, web, dev, dev_hash, {**hashes, "ngram.json.gz": "changed"}, settings)
    with pytest.raises(ValueError, match="split"):
        coverage.check_protocol(dev, web, dev, dev_hash, hashes, settings)
    with pytest.raises(ValueError, match="settings"):
        coverage.check_protocol(lit, {**web, "max_candidates": 8}, dev, dev_hash, hashes, settings)
    with pytest.raises(ValueError, match="pinned UD"):
        coverage.check_protocol(lit, {**web, "source": {**web["source"], "sha256": "changed"}},
                                dev, dev_hash, hashes, settings)
