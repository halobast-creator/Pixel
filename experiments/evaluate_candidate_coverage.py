"""Count how often the published next character occurs in the frozen n-gram shortlist."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from experiments.evaluate_prose import (
    CONTEXT_CHARS, MAX_CANDIDATES, SEED, TARGET_CHARS, WEIGHTS, bundle_hashes, matched_prefix,
)
from experiments.evaluate_web_prose import REVISION, SOURCE_SHA, SOURCE_URL, source_sentences
from pixel.prose import CharNGram


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "japanese_prose"
RANKS = (1, 3, 8, MAX_CANDIDATES)


def read_report(path):
    text = path.read_text(encoding="utf-8")
    return json.loads(text), sha256(text.encode("utf-8")).hexdigest()


def check_protocol(lit, web, dev, dev_hash, hashes, settings):
    protocol = lit["protocol"]
    weight = settings["pixel_weight"]
    if (lit["split"], web["split"], dev["split"]) != ("test", "external_test", "dev"):
        raise ValueError("Incorrect report split")
    if dev["protocol"] != protocol or web["dev_report_sha256"] != dev_hash:
        raise ValueError("Evaluation differs from the development protocol")
    common = {"seed": SEED, "context_chars": CONTEXT_CHARS, "target_chars": TARGET_CHARS}
    if (any(report[k] != v for report in (protocol, web) for k, v in common.items())
            or protocol["decoder"] != "witten-bell-rgb-v1" or protocol["candidate_cap"] != MAX_CANDIDATES
            or web["max_candidates"] != MAX_CANDIDATES or settings["max_candidates"] != MAX_CANDIDATES
            or weight not in WEIGHTS or any(r["selected_weight"] != weight for r in (lit, web, dev))):
        raise ValueError("Candidate evaluation settings differ from the published protocol")
    if protocol["bundle_sha256"] != hashes or web["bundle_sha256"] != hashes:
        raise ValueError("Model bundle differs from the published evaluation")
    if web["reference_work_sha256"] != {"train": protocol["train_sha256"], "dev": dev["work_sha256"],
                                        "test": lit["work_sha256"]}:
        raise ValueError("Published corpus fingerprints do not agree")
    source = web["source"]
    if (source["sha256"], source["revision"], source["url"]) != (SOURCE_SHA, REVISION, SOURCE_URL):
        raise ValueError("External evaluation does not refer to the pinned UD source")


def web_windows(web, sentences):
    if len(sentences) != web["source_sentences"]:
        raise ValueError("Sentence count differs from the external evaluation")
    seen = set()
    for case in web["cases"]:
        identifier, start = case["sent_id"], case["start"]
        if identifier in seen or identifier not in sentences or type(start) is not int or start < 0:
            raise ValueError("Invalid or repeated UD sentence ID or offset")
        seen.add(identifier)
        text = sentences[identifier]
        stop = start + CONTEXT_CHARS
        yield {"prompt": text[start:stop], "expected": text[stop:stop + TARGET_CHARS],
               "matched_prefix_chars": case["matched_prefix_chars"]}


def summarize_coverage(ngram, cases, overall):
    counts = {rank: 0 for rank in RANKS}
    hybrid_correct = 0
    seen = set()
    for row in cases:
        prompt, expected = row["prompt"], row["expected"]
        if len(prompt) != CONTEXT_CHARS or len(expected) != TARGET_CHARS or prompt in seen:
            raise ValueError("Incomplete or repeated evaluation window")
        seen.add(prompt)
        chars = [ch for ch, _ in ngram.candidates(prompt, MAX_CANDIDATES)]
        if "predictions" in row:
            pred = row["predictions"]
            if pred["ngram"][:1] != chars[0] or pred["hybrid"][:1] not in chars:
                raise ValueError("Published next-character prediction differs from the frozen candidates")
            matches = {key: matched_prefix(expected, pred[key]) for key in ("ngram", "hybrid")}
        else:
            matches = row["matched_prefix_chars"]
        if any(type(matches[k]) is not int or not 0 <= matches[k] <= TARGET_CHARS for k in ("ngram", "hybrid")):
            raise ValueError("Invalid published prefix length")
        answer = expected[0]
        if (matches["ngram"] > 0) != (chars[0] == answer):
            raise ValueError("Frozen n-gram top-1 differs from the published result")
        if matches["hybrid"] > 0:
            if answer not in chars:
                raise ValueError("Published hybrid hit is outside its candidate set")
            hybrid_correct += 1
        for rank in RANKS:
            counts[rank] += answer in chars[:rank]
    n = len(seen)
    for method, correct in (("ngram", counts[1]), ("hybrid", hybrid_correct)):
        if not n or overall[method]["n"] != n or overall[method]["correct"]["1"] != correct:
            raise ValueError("Case counts or first-character hits disagree with the published summary")
    return {"n": n, "in_top_k": {str(k): v for k, v in counts.items()},
            "hybrid": {"correct": hybrid_correct, "in_top_32_but_not_selected": counts[MAX_CANDIDATES] - hybrid_correct,
                       "outside_top_32": n - counts[MAX_CANDIDATES]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Local cache for pinned UD Japanese GSD r2.15 test data")
    parser.add_argument("--output", type=Path, required=True, help="New aggregate JSON file")
    parser.add_argument("--bundle", type=Path, default=EXAMPLE / "model")
    for name in ("literature", "web", "dev"):
        parser.add_argument(f"--{name}-report", type=Path, default=EXAMPLE / "evaluation" / f"{name}.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    lit, lit_sha = read_report(args.literature_report)
    web, web_sha = read_report(args.web_report)
    dev, dev_sha = read_report(args.dev_report)
    settings = json.loads((args.bundle / "settings.json").read_bytes())
    hashes = bundle_hashes(args.bundle)
    check_protocol(lit, web, dev, dev_sha, hashes, settings)
    ngram = CharNGram.load(args.bundle / "ngram.json.gz")
    output = {
        "metric": "First Unicode code point after the published prompt; cumulative top-k counts. "
                  "Hybrid selections come from the original evaluation.",
        "context_chars": CONTEXT_CHARS, "ranks": RANKS, "settings": settings, "bundle_sha256": hashes,
        "report_sha256_utf8_lf": {"literature": lit_sha, "web": web_sha, "dev": dev_sha},
        "literature": {"split": lit["split"], "work_sha256": lit["work_sha256"],
                       **summarize_coverage(ngram, lit["cases"], lit["overall"])},
        "web": {"split": web["split"], "source": {key: web["source"][key] for key in
                ("dataset", "release", "revision", "url", "sha256", "license", "attribution", "credits_url")},
                **summarize_coverage(ngram, web_windows(web, source_sentences(args.source)), web["overall"])},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
