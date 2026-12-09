"""Reproduce the 130,560-token warehouse-document benchmark on one local GPU.

Run from the checkout with a separate process for each arm:

    python -m experiments.bench_gguf_long --server SERVER --model TARGET --output target.json
    python -m experiments.bench_gguf_long --server SERVER --model TARGET --draft-model QAT --lookup-cache PIXEL_CACHE --output pixel.json

For the matched QAT control, pass a zero-byte file as --lookup-cache.
All arms first run the same short chats. Then /completion receives the same
token IDs, primes the slot with one output token, and generates twice from
the cached input. Times start before the HTTP request. The report includes
answer hashes, native token counts, and separate prompt and decode timings.
"""

import argparse
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
from time import perf_counter

from experiments.bench_gguf import api, local_server, normalized_decode_tps


DOCUMENT = (
    "以下は倉庫で長期間集めた点検記録です。末尾の依頼を読んで、日本語で回答してください。\n"
    "FILL_MARKER\n"
    "この台帳の設計を引き継いだ新人が、紙の記録から検索しやすい索引を作るための作業計画を提案してください。"
    "台帳に書かれていることから分かる点と推測を区別し、入力、照合、保管、引継ぎの四段階について"
    "具体例を一つずつ含めて、四百字以上の日本語で詳しく説明してください。"
)
PROMPT_COUNT = 130560
CONTEXT_SIZE = 131072


def document_tokens(port, timeout):
    def tokenize(text):
        return api(port, "/tokenize", timeout, {
            "content": text, "add_special": False, "parse_special": True,
        })["tokens"]

    template = api(port, "/apply-template", timeout, {
        "messages": [{"role": "user", "content": DOCUMENT}],
        "chat_template_kwargs": {"enable_thinking": False}, "add_generation_prompt": True,
    })["prompt"]
    first, last = template.split("FILL_MARKER")
    prefix, suffix = tokenize(first), tokenize(last)
    entries = "".join(
        f"The inventory record for aisle {i} was filed after the morning check. "
        "No retrieval key appears in this entry.\n" for i in range(1000)
    )
    block = tokenize(entries)
    needed = PROMPT_COUNT - len(prefix) - len(suffix)
    if not block or needed <= 0:
        raise ValueError("Tokenizer did not leave space for the document body")
    full_blocks, tail = divmod(needed, len(block))
    return prefix + block * full_blocks + block[:tail] + suffix


def short_chats(port, timeout):
    source = Path(__file__).resolve().parents[1] / "docs/measurements/gguf-cache-and-lookup.json"
    prompts = json.loads(source.read_text(encoding="utf-8"))["fresh_prompts"]
    warmup = ("warmup", "一言で挨拶してください。")
    measured = [(key, prompts[key]) for key in ("holdout-1", "holdout-2", "holdout-3")]
    rows = []
    for key, text in [warmup, *measured]:
        payload = {
            "messages": [{"role": "user", "content": text}], "max_tokens": 12 if key == "warmup" else 256,
            "temperature": 0, "seed": 42, "stream": False, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False}, "timings_per_token": True,
        }
        start = perf_counter()
        result = api(port, "/v1/chat/completions", timeout, payload)
        wall = perf_counter() - start
        if key != "warmup":
            answer = result["choices"][0]["message"]["content"]
            rows.append({"id": key, "wall_s": wall, "timings": result["timings"],
                         "decode_tps": normalized_decode_tps(result["timings"]),
                         "output_sha256": hashlib.sha256(answer.encode()).hexdigest()})
    return rows


def measure(port, timeout):
    slots = api(port, "/slots", timeout)
    if len(slots) != 1 or slots[0]["n_ctx"] != CONTEXT_SIZE:
        raise ValueError("Expected a single 131072-token slot")
    chats = short_chats(port, timeout)
    ids = document_tokens(port, timeout)
    rows = []
    for label, limit in (("prime", 1), ("warm-1", 256), ("warm-2", 256)):
        payload = {"prompt": ids, "n_predict": limit, "temperature": 0, "seed": 42,
                   "cache_prompt": True, "id_slot": 0, "stream": False}
        start = perf_counter()
        result = api(port, "/completion", timeout, payload)
        wall = perf_counter() - start
        timings = result["timings"]
        if result.get("truncated") is not False or result["tokens_evaluated"] != len(ids):
            raise ValueError(f"{label}: server did not evaluate the complete document")
        if timings["prompt_n"] + timings["cache_n"] != len(ids):
            raise ValueError(f"{label}: inconsistent prompt and cache counts")
        rows.append({"phase": label, "wall_s": wall, "timings": timings,
                     "decode_tps": normalized_decode_tps(timings), "stop_type": result["stop_type"],
                     "truncated": result["truncated"], "tokens_evaluated": result["tokens_evaluated"],
                     "output_sha256": hashlib.sha256(result["content"].encode()).hexdigest()})
    encoded = json.dumps(ids, separators=(",", ":")).encode()
    return {"ctx_size": CONTEXT_SIZE, "input_tokens": len(ids), "input_sha256": hashlib.sha256(encoded).hexdigest(),
            "short_chats": chats, "long_runs": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--draft-model", type=Path, help="Centroid QAT assistant GGUF, used with --lookup-cache")
    parser.add_argument("--lookup-cache", type=Path, help="Pixel table or an empty file for the matched control")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--ubatch", type=int, default=512)
    args = parser.parse_args()
    if bool(args.draft_model) != bool(args.lookup_cache):
        parser.error("Provide --draft-model and --lookup-cache together")
    if not 0 < args.ubatch <= args.batch:
        parser.error("Expected 0 < ubatch <= batch")
    for path in (args.server, args.model, args.draft_model, args.lookup_cache):
        if path is not None and not path.is_file():
            parser.error(f"File does not exist: {path}")
        if path is not None and path.resolve() == args.output.resolve():
            parser.error("--output must be separate from the runtime, models and lookup cache")

    args.ctx_size, args.gpu_layers, args.parallel = CONTEXT_SIZE, 999, [1]
    args.startup_timeout, args.dll_dir = 180, None
    args.server_args = [
        "--fit", "off", "-fa", "on", "-ctk", "f16", "-ctv", "f16", "-b", str(args.batch),
        "-ub", str(args.ubatch), "--ctx-checkpoints", "0", "--cache-ram", "0", "--no-context-shift",
        "--no-ui", "-bs", "--reasoning", "off", "--reasoning-budget", "-1", "-lv", "4",
    ]
    if args.draft_model:
        os.environ["LLAMA_DRAFT_CENTROIDS"] = "1"
        args.server_args += ["-ngld", "999", "--spec-type", "ngram-cache,draft-mtp", "--spec-draft-n-max", "2",
                             "--lookup-cache-static", str(args.lookup_cache.resolve())]
    try:
        with local_server(args) as port:
            result = measure(port, 1800)
        result.update({"model": args.model.name, "draft": args.draft_model.name if args.draft_model else None,
                       "lookup_sha256": hashlib.sha256(args.lookup_cache.read_bytes()).hexdigest()
                       if args.lookup_cache else None, "batch": args.batch, "ubatch": args.ubatch})
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, HTTPException, KeyError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
