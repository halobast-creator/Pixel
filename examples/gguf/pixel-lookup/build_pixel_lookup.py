"""Compile a CPU Pixel prose bundle's greedy suggestions into llama.cpp b13077 lookup proposals."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess

SEPARATOR = "<bos>"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def tokenize(exe, gguf, text, *, special):
    args = [str(exe), "-m", str(gguf), "--ids", "--no-bos", "--no-escape",
            "--stdin", "--log-disable", "--offline"]
    if not special:
        args.append("--no-parse-special")
    result = subprocess.run(args, input=text.encode("utf-8"), capture_output=True, check=True)
    tokens = json.loads(result.stdout)
    if not isinstance(tokens, list) or any(type(t) is not int or t < 0 for t in tokens):
        raise ValueError("Invalid tokenizer output")
    return tokens


def tokenize_many(exe, gguf, texts):
    # Independent fragments in one vocab-only CPU invocation. Verify sample boundaries
    # against normal literal tokenization (including leading spaces and newlines).
    if any(re.search(r"<[^<>]{1,256}>", s) for s in texts):
        raise ValueError("Special-token-like text cannot be used in the batched tokenizer")
    delimiter = tokenize(exe, gguf, SEPARATOR, special=True)
    if len(delimiter) != 1:
        raise ValueError("The target tokenizer must have a single <bos> token")
    raw = tokenize(exe, gguf, SEPARATOR.join(texts), special=True)
    chunks = [[]]
    for token in raw:
        if token == delimiter[0]:
            chunks.append([])
        else:
            chunks[-1].append(token)
    if len(chunks) != len(texts):
        raise ValueError("The tokenizer did not preserve document boundaries")
    for i in {0, len(texts)//2, len(texts)-1}:
        if chunks[i] != tokenize(exe, gguf, texts[i], special=False):
            raise ValueError("Batched tokenizer differs from literal tokenizer")
    return chunks


def build_rows(samples, token_rows):
    weights = defaultdict(Counter)
    boundary_skips = 0
    for i in range(len(samples)):
        prefix, completed = token_rows[2*i:2*i+2]
        # A merge that crosses the cursor changes existing target token IDs.
        # Discard the whole suggestion in that case.
        if completed[:len(prefix)] != prefix:
            boundary_skips += 1
            continue
        for j in range(max(len(prefix), 2), len(completed)):
            weights[tuple(completed[j-2:j])][completed[j]] += 1
    return weights, boundary_skips


def encode_cache(weights):
    data = bytearray()
    eligible = {}
    for key, counters in sorted(weights.items()):
        ordered = counters.most_common()
        token, count = ordered[0]
        # Keep independent, repeated observations and an unambiguous majority.
        if count < 2 or 2 * count <= sum(counters.values()):
            continue
        eligible[key] = token
        data.extend(struct.pack("<5i", *key, -1, -1, len(counters)))
        for follower, observations in sorted(counters.items()):
            data.extend(struct.pack("<2i", follower, observations))
    return bytes(data), eligible


def seed_prompts(spec):
    return list(dict.fromkeys([lead+tail for lead in spec["leads"] for tail in spec["tails"]]
                              + spec["standalone"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True, help="llama-tokenize from the b13077 CPU release")
    parser.add_argument("--seeds", type=Path, default=Path(__file__).with_name("pixel-lookup-seeds.json"))
    parser.add_argument("--output", type=Path, required=True, help="New .ngram file; .manifest.json is written beside it")
    parser.add_argument("--chars", type=int, default=8)
    args = parser.parse_args()
    manifest_path = args.output.with_suffix(".manifest.json")
    if args.output.exists() or manifest_path.exists():
        parser.error("output cache or manifest already exists")
    if not 1 <= args.chars <= 32:
        parser.error("--chars must be 1 through 32")
    import torch
    from pixel.engine import PixelEngine
    torch.set_num_threads(1)
    engine = PixelEngine(args.bundle, device="cpu", backend="optimized")
    prompts = seed_prompts(json.loads(args.seeds.read_text(encoding="utf-8-sig")))
    samples = []
    for i, prefix in enumerate(prompts, start=1):
        suffix = engine.complete(prefix, max_chars=args.chars, temperature=0.0, seed=0)
        samples.append((prefix, prefix+suffix))
        if i % 250 == 0:
            print(f"Pixel proposals: {i}/{len(prompts)}", flush=True)
    token_rows = tokenize_many(args.tokenizer, args.gguf, [s for pair in samples for s in pair])
    weights, boundary_skips = build_rows(samples, token_rows)
    blob, eligible = encode_cache(weights)
    if not eligible:
        raise ValueError("No repeated unambiguous Pixel suggestions")
    sample_sha = hashlib.sha256(json.dumps(samples, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    manifest = {
        "format": "llama.cpp b13077 static two-token lookup cache, little-endian int32",
        "generator": {"class": "PixelEngine.complete", "backend": "optimized", "cpu_threads": 1,
                      "temperature": 0.0, "seed": 0, "max_chars": args.chars, "torch": str(torch.__version__),
                      "files_sha256": {p.relative_to(args.bundle).as_posix(): digest(p)
                                       for p in sorted(args.bundle.rglob("*")) if p.is_file()}},
        "inputs": {"seed_source": args.seeds.name, "seed_source_sha256": digest(args.seeds),
                   "unique_prefixes": len(prompts), "proposals_sha256": sample_sha,
                   "boundary_retokenizations_skipped": boundary_skips,
                   "provenance": "Handwritten prefix fragments only. Only tokens in CPU Pixel-generated suffixes become proposed followers. No evaluation prompts, reference outputs or target generations."},
        "tokenizer": {"program": args.tokenizer.name, "program_sha256": digest(args.tokenizer),
                      "llama_library_sha256": digest(args.tokenizer.with_name("llama.dll")),
                      "target_gguf": args.gguf.name, "target_gguf_sha256": digest(args.gguf),
                      "options": "no BOS, literal text; <bos> used only to batch independent documents"},
        "selection": "Each emitted follower counts once at its generated position. Retain contexts whose top follower was observed at least twice and claimed a strict majority. Store actual counts for every follower of each retained context.",
        "per_key_context_tokens": 2, "candidate_contexts": len(weights), "stored_contexts": len(eligible),
        "accepted_input": "The verifier may use in-context lookup or use this table to weight its in-context candidates before the static fallback.",
        "cache_bytes": len(blob), "cache_sha256": hashlib.sha256(blob).hexdigest(),
        "reproducer_sha256": digest(Path(__file__)),
        "native_format_source": "https://github.com/ggml-org/llama.cpp/blob/b13077/common/ngram-cache.cpp"
    }
    with args.output.open("xb") as target:
        target.write(blob)
    with manifest_path.open("x", encoding="utf-8", newline="\n") as target:
        json.dump(manifest, target, indent=2, ensure_ascii=False)
        target.write("\n")
    print(json.dumps({"cache_sha256": manifest["cache_sha256"], "contexts": len(eligible), "bytes": len(blob)}))


if __name__ == "__main__":
    main()
