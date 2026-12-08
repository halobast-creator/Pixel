"""Measure the frozen prose bundle on contemporary news/blog sentences from UD Japanese GSD."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import unicodedata
from urllib.request import urlopen

from experiments.evaluate_prose import (
    CONTEXT_CHARS, MAX_CANDIDATES, MODELS, SEED, TARGET_CHARS, WEIGHTS,
    bundle_hashes, evaluate, matched_prefix, read_works, summarize, text_hashes,
)


REVISION = "8e5794fae6d25796437a64a08c497a5c870b7b09"
REPOSITORY = "https://github.com/UniversalDependencies/UD_Japanese-GSD"
SOURCE_URL = (
    "https://raw.githubusercontent.com/UniversalDependencies/UD_Japanese-GSD/"
    f"{REVISION}/ja_gsd-ud-test.conllu"
)
SOURCE_SHA = "980d24fb9b245880454c088938b8417c13066b169b4f9246a060e2ef8be0c2ac"
CASE_LIMIT = 128


def source_sentences(path):
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(SOURCE_URL, timeout=45) as response:
            raw = response.read()
    if sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("External test set does not match pinned UD Japanese GSD r2.15 bytes")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
    sentences = {}
    for block in raw.decode("utf-8").strip().split("\n\n"):
        metadata = dict(line[2:].split(" = ", 1) for line in block.splitlines()
                        if line.startswith("# ") and " = " in line)
        sent_id = metadata["sent_id"]
        if sent_id in sentences:
            raise ValueError(f"Duplicate source sentence ID {sent_id}")
        sentences[sent_id] = metadata["text"]
    return sentences


def normalize(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def select(sentences, reference_works):
    width = CONTEXT_CHARS + TARGET_CHARS
    references = [normalize(text) for text in reference_works]
    rng = random.Random(f"{SEED}/UD_Japanese-GSD/r2.15/test")
    items = list(sentences.items())
    rng.shuffle(items)
    seen_text, seen_prompt = set(), set()
    rows, rejected = [], Counter()
    for sent_id, text in items:
        if len(text) < width:
            rejected["too_short"] += 1
            continue
        sentence_key = normalize(text)
        if sentence_key in seen_text:
            rejected["duplicate_sentence"] += 1
            continue
        seen_text.add(sentence_key)
        # Choose a position within each sentence without looking at any predictions.
        start = rng.randrange(len(text) - width + 1)
        prompt = text[start:start + CONTEXT_CHARS]
        key = normalize(prompt)
        if not key or key in seen_prompt:
            rejected["empty_or_duplicate_prompt"] += 1
            continue
        if any(key in work for work in references):
            rejected["prompt_seen_in_prose_corpus"] += 1
            continue
        seen_prompt.add(key)
        rows.append(dict(sent_id=sent_id, start=start, prompt=prompt,
                         expected=text[start + CONTEXT_CHARS:start + width]))
    if not rows:
        raise ValueError("No eligible external test windows")
    return rows[:CASE_LIMIT], dict(rejected), len(rows)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Aozora train/dev/test corpus")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--dev-report", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True, help="Local cache for the pinned test .conllu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output report path")

    works = {split: read_works(args.data / split) for split in ("train", "dev", "test")}
    hashes = {split: text_hashes(texts) for split, texts in works.items()}
    # Hash canonical UTF-8/LF text so a Windows checkout and a source ZIP agree.
    dev_bytes = args.dev_report.read_text(encoding="utf-8").encode("utf-8")
    dev = json.loads(dev_bytes)
    settings = json.loads((args.bundle / "settings.json").read_bytes())
    weight = settings["pixel_weight"]
    protocol = dev["protocol"]
    if (dev["split"] != "dev" or weight != dev["selected_weight"] or weight not in WEIGHTS
            or settings["max_candidates"] != MAX_CANDIDATES or protocol["candidate_cap"] != MAX_CANDIDATES
            or protocol["context_chars"] != CONTEXT_CHARS or protocol["target_chars"] != TARGET_CHARS
            or protocol["train_sha256"] != hashes["train"] or dev["work_sha256"] != hashes["dev"]
            or protocol["bundle_sha256"] != bundle_hashes(args.bundle)):
        parser.error("Bundle settings, checkpoint or corpus do not match the development report")

    sentences = source_sentences(args.source)
    rows, reasons, eligible = select(sentences, (text for split in works.values() for text in split.values()))
    torch.set_num_threads(2)
    evaluate(rows, args.bundle, works["train"], (weight,))
    cases = []
    for row in rows:
        row["predictions"]["hybrid"] = row["predictions"][f"hybrid_{weight}"]
        lengths = {m: matched_prefix(row["expected"], row["predictions"][m]) for m in MODELS}
        cases.append(dict(sent_id=row["sent_id"], start=row["start"], matched_prefix_chars=lengths))
    overall = {method: summarize(rows, method) for method in MODELS}
    report = dict(
        split="external_test", source=dict(
            dataset="UD Japanese GSD", release="r2.15", revision=REVISION, url=SOURCE_URL,
            sha256=SOURCE_SHA, license="CC BY-SA 4.0",
            license_url=f"{REPOSITORY}/blob/{REVISION}/LICENSE.txt",
            attribution="UD Japanese GSD contributors; original sentences from Google UDT 2.0",
            credits_url=f"{REPOSITORY}/blob/{REVISION}/README.md#acknowledgments",
            genre="news, blog", documentation="https://universaldependencies.org/treebanks/ja_gsd/"),
        extraction="Use # text, one randomly positioned 32+8 window per sentence; reject duplicate "
                   "sentences/prompts and prompts found in Aozora train/dev/test after NFKC and whitespace removal. "
                   "Offsets and prefix lengths count Unicode code points.",
        source_sentences=len(sentences), eligible_windows=eligible, rejected=reasons, case_limit=CASE_LIMIT,
        seed=SEED, context_chars=CONTEXT_CHARS, target_chars=TARGET_CHARS, selected_weight=weight,
        max_candidates=MAX_CANDIDATES, dev_report_sha256=sha256(dev_bytes).hexdigest(),
        bundle_sha256=protocol["bundle_sha256"], reference_work_sha256=hashes,
        overall=overall, cases=cases,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(overall, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
