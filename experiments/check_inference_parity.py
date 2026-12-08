"""Replay the frozen 192 literary and 128 UD prompts through both prose inference backends."""

import argparse
import hashlib
import json
from pathlib import Path

from experiments.evaluate_prose import bundle_hashes, matched_prefix, read_works, text_hashes
from experiments.evaluate_web_prose import SOURCE_SHA, source_sentences


BACKENDS = ("reference", "optimized")
# Canonical UTF-8/LF hashes of the published evaluations, also recorded by the drafting replay.
REPORTS = {
    "literary": "06103bb3e4de05026b9009e3b27abe325f169ebacac0f9d909b2b8d926058ea2",
    "web": "63cf4e5a81e3ae62ac01e5e7de06a5a9fed13871dbc79e144cd2dd7c0425c70f",
}


def load_report(path, domain):
    raw = path.read_text(encoding="utf-8").encode("utf-8")
    if hashlib.sha256(raw).hexdigest() != REPORTS[domain]:
        raise ValueError(f"Expected the published {domain} report")
    return json.loads(raw)


def replay(rows, texts, domain, model, ngram, settings):
    from pixel.prose import generate_prose

    digests = {backend: hashlib.sha256() for backend in BACKENDS}
    same, legacy_matches = 0, 0
    differences = []
    for row in rows:
        identifier = row["work"] if domain == "literary" else row["sent_id"]
        start = row["start"]
        source = texts[identifier]
        prompt, expected = source[start:start + 32], source[start + 32:start + 40]
        if start < 0 or len(prompt) != 32 or len(expected) != 8:
            raise ValueError("Source offset does not contain the full published evaluation window")
        if domain == "literary" and (row["prompt"] != prompt or row["expected"] != expected):
            raise ValueError("Published literary window differs from its source")
        predictions = {}
        for backend in BACKENDS:
            output = generate_prose(model, ngram, prompt, max_chars=8, temperature=0, backend=backend,
                                    pixel_weight=settings["pixel_weight"], max_candidates=settings["max_candidates"])
            if not output.startswith(prompt) or len(output) != 40:
                raise ValueError("Backend returned an invalid prefix or suffix length")
            predictions[backend] = output[32:]
            # Only the final aggregate digest leaves the process.
            record = json.dumps([identifier, start, output[32:]], ensure_ascii=False, separators=(",", ":"))
            digests[backend].update((record + "\n").encode("utf-8"))
        equal = predictions["reference"] == predictions["optimized"]
        if domain == "literary":
            legacy = predictions["reference"] == row["predictions"]["hybrid"]
        else:
            legacy = matched_prefix(expected, predictions["reference"]) == row["matched_prefix_chars"]["hybrid"]
        same += equal
        legacy_matches += legacy
        if not (equal and legacy):
            differences.append(dict(source=identifier, start=start, backends_equal=equal, matches_previous=legacy))
    return dict(cases=len(rows), identical_backend_outputs=same, previous_matches=legacy_matches,
                previous_check="full predicted suffix" if domain == "literary" else "stored matching-prefix length",
                output_sha256={name: digest.hexdigest() for name, digest in digests.items()}, differences=differences)


def main():
    import torch
    import transformers
    from pixel import PixelForCausalLM
    from pixel.prose import CharNGram

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "bundle", "literary", "web", "source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.source.is_file():
        parser.error("Provide an unused output path and the existing pinned UD test file")
    literary, web = (load_report(getattr(args, domain), domain) for domain in ("literary", "web"))
    works = read_works(args.data / "test")
    hashes = bundle_hashes(args.bundle)
    settings = json.loads((args.bundle / "settings.json").read_bytes())
    if (len(literary["cases"]) != 192 or len(web["cases"]) != 128 or web["source"]["sha256"] != SOURCE_SHA
            or text_hashes(works) != literary["work_sha256"] or hashes != literary["protocol"]["bundle_sha256"]
            or hashes != web["bundle_sha256"] or settings["pixel_weight"] != literary["selected_weight"]
            or settings["pixel_weight"] != web["selected_weight"] or settings["max_candidates"] != web["max_candidates"]):
        parser.error("Expected the published checkpoint, settings and literary text")
    sentences = source_sentences(args.source)
    torch.set_num_threads(2)
    model = PixelForCausalLM.from_pretrained(args.bundle / "pixel", local_files_only=True).cpu().float().eval()
    ngram = CharNGram.load(args.bundle / "ngram.json.gz")
    with torch.inference_mode():
        results = {
            "literary": replay(literary["cases"], works, "literary", model, ngram, settings),
            "web": replay(web["cases"], sentences, "web", model, ngram, settings),
        }
    report = dict(torch=torch.__version__, transformers=transformers.__version__, device="cpu", threads=2,
                  dtype=str(next(model.parameters()).dtype), greedy_chars=8, settings=settings,
                  bundle_sha256=hashes, published_report_sha256=REPORTS, ud_source_sha256=SOURCE_SHA,
                  digest_format="SHA-256 of UTF-8 JSON lines [source ID, start, predicted suffix] in published order.",
                  results=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(results))
    if any(group["differences"] for group in results.values()):
        raise SystemExit("Published evaluation replay detected a mismatch")


if __name__ == "__main__":
    main()
