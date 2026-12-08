"""Evaluate eight-character Japanese prose continuations on held-out works."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path


SEED = 1729
CONTEXT_CHARS = 32
TARGET_CHARS = 8
WEIGHTS = (0.1, 0.25, 0.5)
MAX_CANDIDATES = 32
MODELS = ("modal", "ngram", "pixel", "hybrid")


def read_works(directory):
    works = {p.stem: p.read_text(encoding="utf-8-sig") for p in sorted(directory.glob("*.txt"))}
    if not works or not all(works.values()):
        raise ValueError(f"Expected nonempty UTF-8 works in {directory}")
    return works


def text_hashes(works):
    return {work: hashlib.sha256(text.encode()).hexdigest() for work, text in works.items()}


def bundle_hashes(bundle):
    files = [bundle / "ngram.json.gz", bundle / "pixel" / "config.json"]
    weights = sorted((bundle / "pixel").glob("*.safetensors"))
    if not weights:
        raise ValueError("Expected local safetensors checkpoint in bundle/pixel")
    hashes = {}
    for path in [*files, *weights]:
        if path.suffix == ".json":
            # Git checkouts may use LF or CRLF for the same text.
            hashes[path.relative_to(bundle).as_posix()] = hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
            continue
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1048576), b""):
                digest.update(block)
        hashes[path.relative_to(bundle).as_posix()] = digest.hexdigest()
    return hashes


def sample_cases(works, train_texts, split, requested, excluded=()):
    """Take equally many distinct, non-overlapping mid-paragraph windows per work."""
    width = CONTEXT_CHARS + TARGET_CHARS
    seen = set(excluded)
    by_work = {}
    for name, text in works.items():
        rng = random.Random(f"{SEED}/{split}/{name}")
        starts = list(range(1, len(text) - width + 1))
        rng.shuffle(starts)
        occupied = bytearray(len(text))
        rows = []
        for start in starts:
            stop = start + width
            window = text[start:stop]
            if any(occupied[start:stop]) or "\n" in window:
                continue
            prompt = window[:CONTEXT_CHARS]
            if prompt in seen or any(window in train for train in train_texts):
                continue
            rows.append(dict(work=name, start=start, prompt=prompt, expected=window[CONTEXT_CHARS:]))
            occupied[start:stop] = b"\x01" * width
            seen.add(prompt)
            if len(rows) == requested:
                break
        by_work[name] = rows
    available = {name: len(rows) for name, rows in by_work.items()}
    count = min(available.values())
    if count < 24:
        raise ValueError(f"Need at least 24 eligible windows per work; sampled {available}")
    return [row for rows in by_work.values() for row in rows[:count]], available


def matched_prefix(expected, actual):
    for i, (left, right) in enumerate(zip(expected, actual)):
        if left != right:
            return i
    return min(len(expected), len(actual))


def summarize(rows, key):
    lengths = [matched_prefix(r["expected"], r["predictions"][key]) for r in rows]
    n = len(lengths)
    correct = {str(k): sum(length >= k for length in lengths) for k in (1, 3, 8)}
    return dict(n=n, correct=correct, accuracy={k: v / n for k, v in correct.items()},
                mean_prefix_chars=sum(lengths) / n)


def best_weight(scores):
    return max(scores, key=lambda w: (scores[w]["correct"]["1"], scores[w]["mean_prefix_chars"], -w))


def evaluate(rows, bundle, train, weights):
    from pixel import PixelForCausalLM
    from pixel.prose import CharNGram, generate_prose

    model = PixelForCausalLM.from_pretrained(bundle / "pixel", local_files_only=True).cpu().eval()
    ngram = CharNGram.load(bundle / "ngram.json.gz")
    counts = Counter()
    for text in train.values():
        counts.update(text)
    modal = min(counts, key=lambda ch: (-counts[ch], ch))
    for row in rows:
        prompt = row["prompt"]
        predictions = {"modal": modal * TARGET_CHARS}
        # Eleven new RGB triplets cover eight UTF-8 code points even at four bytes each.
        raw = model.generate_text(prompt, max_new_pixels=(4 * TARGET_CHARS + 2) // 3, greedy=True)
        predictions["pixel"] = raw[len(prompt):len(prompt) + TARGET_CHARS]
        for weight in (0.0, *weights):
            generated = generate_prose(model if weight else None, ngram, prompt, max_chars=TARGET_CHARS,
                                       pixel_weight=weight, max_candidates=MAX_CANDIDATES, temperature=0)
            key = f"hybrid_{weight}" if weight else "ngram"
            predictions[key] = generated[len(prompt):]
        row["predictions"] = predictions


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Root with train, dev and test directories")
    parser.add_argument("--bundle", required=True, type=Path, help="Root with pixel/ and ngram.json.gz")
    parser.add_argument("--split", required=True, choices=("dev", "test"))
    parser.add_argument("--dev-report", type=Path, help="Development report that freezes test settings")
    parser.add_argument("--freeze-settings", action="store_true", help="On dev, write the selected settings into the bundle")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-work", type=int, default=64, help="Requested number of cases per work (min 24)")
    args = parser.parse_args()
    if (args.split == "test") != bool(args.dev_report):
        parser.error("Supply --dev-report only when running the final test split")
    if args.freeze_settings and (args.split != "dev" or (args.bundle / "settings.json").exists()):
        parser.error("--freeze-settings needs a dev run and a bundle without settings.json")
    if args.per_work < 24:
        parser.error("--per-work must be at least 24")
    if args.output.exists():
        parser.error("Choose a new output file; an evaluation report already exists at this path")

    torch.set_num_threads(2)
    train = read_works(args.data / "train")
    works = read_works(args.data / args.split)
    protocol = dict(decoder="witten-bell-rgb-v1", seed=SEED, context_chars=CONTEXT_CHARS, target_chars=TARGET_CHARS,
                    per_work_requested=args.per_work, candidate_cap=MAX_CANDIDATES, dev_weights=list(WEIGHTS),
                    train_sha256=text_hashes(train), bundle_sha256=bundle_hashes(args.bundle))
    excluded = []
    weights = WEIGHTS
    if args.dev_report:
        dev = json.loads(args.dev_report.read_text(encoding="utf-8"))
        if dev["split"] != "dev" or dev["protocol"] != protocol or dev["selected_weight"] not in WEIGHTS:
            parser.error("Dev report does not match this bundle, training corpus or evaluation settings")
        if dev["work_sha256"] != text_hashes(read_works(args.data / "dev")):
            parser.error("Development works have changed since weight selection")
        saved_settings = args.bundle / "settings.json"
        if saved_settings.exists():
            expected = {"pixel_weight": dev["selected_weight"], "max_candidates": MAX_CANDIDATES}
            if json.loads(saved_settings.read_text(encoding="utf-8")) != expected:
                parser.error("Bundle settings differ from the development selection")
        excluded = [row["prompt"] for row in dev["cases"]]
        weights = (dev["selected_weight"],)

    rows, available = sample_cases(works, train.values(), args.split, args.per_work, excluded)
    evaluate(rows, args.bundle, train, weights)
    grid = {weight: summarize(rows, f"hybrid_{weight}") for weight in weights}
    weight = best_weight(grid)
    for row in rows:
        row["predictions"]["hybrid"] = row["predictions"][f"hybrid_{weight}"]
        for w in weights:
            del row["predictions"][f"hybrid_{w}"]
    overall = {method: summarize(rows, method) for method in MODELS}
    per_work = {}
    for name in works:
        subset = [row for row in rows if row["work"] == name]
        per_work[name] = {method: summarize(subset, method) for method in MODELS}
    report = dict(split=args.split, protocol=protocol, selected_weight=weight, work_sha256=text_hashes(works),
                  eligible_found_capped=available, per_work_actual=len(rows) // len(works),
                  overall=overall, per_work=per_work, cases=rows)
    if args.split == "dev":
        report["weight_grid"] = grid
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    if args.freeze_settings:
        with (args.bundle / "settings.json").open("x", encoding="utf-8", newline="\n") as stream:
            json.dump({"pixel_weight": weight, "max_candidates": MAX_CANDIDATES}, stream, indent=2)
            stream.write("\n")
    print(f"{args.split}: {len(rows)} cases, hybrid weight {weight}", flush=True)
    print(json.dumps(overall, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
