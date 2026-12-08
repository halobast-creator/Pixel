"""Simulate character entry and whole-suggestion Tab acceptance on unseen Japanese text."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import time

from experiments.evaluate_prose import bundle_hashes, read_works, text_hashes
from experiments.evaluate_web_prose import SOURCE_SHA, normalize, source_sentences


SEED = 1729
PRIME = 32
HISTORY = 8192
METHODS = ("fixed_eight", "short_no_history", "short_history")


@dataclass(frozen=True)
class Window:
    domain: str
    source_id: str
    text: str
    start: int
    length: int


def grams(text):
    key = normalize(text)
    return {key[i:i + PRIME] for i in range(len(key) - PRIME + 1)}


def is_new(keys, blocked_keys, corpus):
    # A copied passage may start inside either the prompt or the measured suffix.
    return bool(keys) and keys.isdisjoint(blocked_keys) and not any(
        key in book for key in keys for book in corpus
    )


def select_windows(works, sentences, old_test, old_web):
    """Select by source and seed before model loading. Reject 32-character normalized overlaps."""
    used_offsets = defaultdict(list)
    blocked_keys = set()
    old_web_ids = set()
    for row in old_test["cases"]:
        start = row["start"]
        old = row["prompt"] + row["expected"]
        if works["test"][row["work"]][start:start + len(old)] != old:
            raise ValueError("Literary reference case does not match source text")
        used_offsets[row["work"]].append((start, start + len(old)))
        blocked_keys.update(grams(old))
    for row in old_web["cases"]:
        old_web_ids.add(row["sent_id"])
        blocked_keys.update(grams(sentences[row["sent_id"]]))

    references = [normalize(text) for split in ("train", "dev") for text in works[split].values()]
    cases = []
    for work, text in sorted(works["test"].items()):
        # Tile the unmeasured gaps before shuffling: random greedy offsets can
        # needlessly fragment the shortest work and make the requested count impossible.
        used = sorted(used_offsets[work])
        gaps = list(zip([0] + [stop for _, stop in used], [start for start, _ in used] + [len(text)]))
        for length in (80, 64):
            rng = random.Random(f"{SEED}/drafting/literary/{work}/{length}")
            width = PRIME + length
            starts = []
            for left, right in gaps:
                count, spare = divmod(right - left, width)
                first = left + rng.randint(0, spare)
                starts.extend(first + i * width for i in range(count))
            rng.shuffle(starts)
            selected = []
            trial_keys = blocked_keys.copy()
            for start in starts:
                keys = grams(text[start:start + width])
                if not is_new(keys, trial_keys, references):
                    continue
                selected.append(Window("literary", work, text, start, length))
                trial_keys.update(keys)
                if len(selected) == 8:
                    break
            if len(selected) == 8:
                cases.extend(selected)
                blocked_keys = trial_keys
                break
        else:
            raise ValueError(f"Eight independent literary windows unavailable for {work}")

    references.extend(normalize(text) for text in works["test"].values())
    ids = sorted(set(sentences) - old_web_ids)
    random.Random(f"{SEED}/drafting/web").shuffle(ids)
    n = 0
    for sent_id in ids:
        text = sentences[sent_id]
        if len(text) < PRIME + 32:
            continue
        keys = grams(text[:PRIME + 32])
        if not is_new(keys, blocked_keys, references):
            continue
        cases.append(Window("web", sent_id, text, 0, 32))
        blocked_keys.update(keys)
        n += 1
        if n == 32:
            break
    if n < 32:
        raise ValueError(f"Only {n} independent web sentences available")
    return cases


def simulate(case, suggest):
    """The predictor gets only earlier characters. A rejected or empty suggestion costs one character."""
    start = case.start + PRIME
    end = start + case.length
    cursor = start
    typed = tabs = shown = 0
    started = time.perf_counter()
    while cursor < end:
        source_start = max(0, cursor - HISTORY)
        prefix = case.text[source_start:cursor]
        suggestion = suggest(prefix)
        shown += bool(suggestion)
        # The evaluator checks the reference only after receiving the full suggestion.
        if len(suggestion) >= 2 and case.text.startswith(suggestion, cursor, end):
            cursor += len(suggestion)
            tabs += 1
        else:
            cursor += 1
            typed += 1
    return dict(characters=case.length, typed_characters=typed, accepted_tabs=tabs,
                suggestions_shown=shown, elapsed_seconds=time.perf_counter() - started)


def summarize(rows):
    totals = {key: sum(row[key] for row in rows) for key in
              ("characters", "typed_characters", "accepted_tabs", "suggestions_shown", "elapsed_seconds")}
    operations = totals["typed_characters"] + totals["accepted_tabs"]
    saved = totals["characters"] - operations
    shown = totals["suggestions_shown"]
    totals.update(requests=operations, operations=operations, operations_saved=saved,
                  accepted_characters=totals["characters"] - totals["typed_characters"],
                  saving_rate=saved / totals["characters"],
                  acceptance_rate=totals["accepted_tabs"] / shown if shown else None)
    return totals


def grouped_results(rows):
    return {method: summarize([row["methods"][method] for row in rows]) for method in METHODS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Aozora train/dev/test root")
    parser.add_argument("--bundle", type=Path, required=True, help="Frozen local prose model bundle")
    parser.add_argument("--source", type=Path, required=True, help="Existing pinned UD GSD test .conllu")
    parser.add_argument("--previous-test", type=Path, required=True, help="Previous literary test report")
    parser.add_argument("--previous-web", type=Path, required=True, help="Previous external test report")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output report already exists; choose a new path")
    if not args.source.is_file():
        parser.error("Provide the existing local UD source file")

    works = {split: read_works(args.data / split) for split in ("train", "dev", "test")}
    corpus_hashes = {split: text_hashes(texts) for split, texts in works.items()}
    old_test = json.loads(args.previous_test.read_bytes())
    old_web = json.loads(args.previous_web.read_bytes())
    settings = json.loads((args.bundle / "settings.json").read_bytes())
    hashes = bundle_hashes(args.bundle)
    if (old_test["split"] != "test" or old_web["split"] != "external_test"
            or old_test["work_sha256"] != corpus_hashes["test"]
            or old_test["protocol"]["train_sha256"] != corpus_hashes["train"]
            or old_web["reference_work_sha256"] != corpus_hashes
            or old_web["source"]["sha256"] != SOURCE_SHA
            or hashes != old_web["bundle_sha256"] or hashes != old_test["protocol"]["bundle_sha256"]
            or settings["pixel_weight"] != old_test["selected_weight"]
            or settings["pixel_weight"] != old_web["selected_weight"]
            or settings["max_candidates"] != old_test["protocol"]["candidate_cap"]
            or settings["max_candidates"] != old_web["max_candidates"]):
        parser.error("Corpus, bundle or settings differ from the previous evaluations")
    cases = select_windows(works, source_sentences(args.source), old_test, old_web)

    import torch
    from pixel import PixelForCausalLM
    from pixel.drafting import draft_suggestion
    from pixel.prose import CharNGram, generate_prose

    torch.set_num_threads(2)
    ngram = CharNGram.load(args.bundle / "ngram.json.gz")
    model = PixelForCausalLM.from_pretrained(args.bundle / "pixel", local_files_only=True).cpu().eval()

    def fixed(prefix):
        text = generate_prose(model, ngram, prefix, max_chars=8, pixel_weight=settings["pixel_weight"],
                              max_candidates=settings["max_candidates"], temperature=0)
        return text[len(prefix):]

    predictors = {
        "fixed_eight": fixed,
        "short_no_history": lambda prefix: draft_suggestion(model, ngram, settings, prefix, use_history=False),
        "short_history": lambda prefix: draft_suggestion(model, ngram, settings, prefix, use_history=True),
    }
    rows = []
    for case in cases:
        results = {method: simulate(case, predictor) for method, predictor in predictors.items()}
        rows.append(dict(domain=case.domain, source_id=case.source_id, start=case.start, target_chars=case.length,
                         initial_history_chars=min(HISTORY, case.start + PRIME), methods=results))
    domains = {domain: grouped_results([r for r in rows if r["domain"] == domain]) for domain in ("literary", "web")}
    per_work = {work: grouped_results([r for r in rows if r["domain"] == "literary" and r["source_id"] == work])
                for work in works["test"]}
    previous = {key: hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
                for key, path in (("literary", args.previous_test), ("web", args.previous_web))}
    report = dict(
        protocol=dict(seed=SEED, prime_chars=PRIME, max_history_chars=HISTORY, min_accept_chars=2,
                      literary_chars_preferred=80, literary_chars_if_insufficient_windows=64,
                      web_chars_per_case=32, deduplicated_chars=PRIME,
                      decision="Accept in one Tab only when the entire offered suffix matches the remaining reference; "
                               "otherwise type one character. Prompt entry, reading, IME and rendering are unmeasured.",
                      timing="Elapsed inference and simulation time after local model loading; CPU, two Torch threads."),
        settings=settings, corpus_sha256=corpus_hashes, ud_source_sha256=SOURCE_SHA,
        previous_report_sha256=previous, bundle_sha256=hashes, by_domain=domains,
        overall=grouped_results(rows), per_literary_work=per_work, cases=rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(domains, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
