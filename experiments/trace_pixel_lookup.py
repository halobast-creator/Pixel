"""Attribute static Pixel lookup proposals in a single fresh llmash text request.

Run llmash with one slot, -lv 5, LLAMA_TRACE=1, no dynamic lookup file and
no synthetic acceptance. Save the exact prompt IDs (including its initial
special tokens) and /completion return_tokens as prompt_tokens and
output_tokens in a local JSON file. Then run, for example:

    python experiments/trace_pixel_lookup.py --cache pixel.ngram --log server.log \
        --tokens request-ids.json --output audit.json

The result separates the first rejected token from the untested remainder
of each draft. A matching cache entry alone cannot establish provenance.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import struct


def read_cache(path):
    """Read the generator's b13077 little-endian format with strict-majority winners."""
    table = {}
    with path.open("rb") as source:
        while header := source.read(20):
            if len(header) != 20:
                raise ValueError("Truncated cache header")
            a, b, pad1, pad2, count = struct.unpack("<5i", header)
            if min(a, b) < 0 or pad1 != -1 or pad2 != -1 or not 1 <= count <= 262144 or (a, b) in table:
                raise ValueError("Invalid cache header")
            payload = source.read(8 * count)
            if len(payload) != 8 * count:
                raise ValueError("Truncated cache followers")
            followers = dict(struct.iter_unpack("<2i", payload))
            if len(followers) != count or any(token < 0 or n <= 0 for token, n in followers.items()):
                raise ValueError("Invalid cache followers")
            winner = max(followers, key=followers.get)
            if followers[winner] < 2 or 2 * followers[winner] <= sum(followers.values()):
                raise ValueError("Expected a cache produced by build_pixel_lookup.py")
            table[a, b] = winner
    return table


def context_can_propose(frozen, suffix):
    # Counting the complete committed history includes every n-gram that
    # the per-request native cache could have observed across update chunks.
    for n, minimum in enumerate((2, 2, 1, 1), start=1):
        key = suffix[-n:]
        if len(key) == n and sum(frozen[i:i+n] == key for i in range(len(frozen)-n)) >= minimum:
            return True
    return False


def analyze(lines, prompt, output, table):
    for ids in (prompt, output):
        if not isinstance(ids, list) or any(type(t) is not int or t < 0 for t in ids):
            raise ValueError("Expected integer token-ID arrays")
    if not prompt:
        raise ValueError("Missing prompt tokens")
    stream = prompt + output
    seen = []
    pending = None
    verified = []
    other = Counter()
    saw_drafter = False
    for line in lines:
        if "restore checkpoint)" in line:
            raise ValueError("Checkpoint replay is unsupported")
        match = re.search(r"draft candidate: token=(\d+)", line)
        if match:
            seen.append(int(match[1]))
        match = re.search(r"called impl ([\w-]+), hist size = (\d+), call_count = \d+, gen = (\d+)", line)
        if match:
            if pending is not None:
                raise ValueError("New draft before previous verification; use one fresh request with LLAMA_TRACE=1")
            source, history_size, length = match[1], int(match[2]), int(match[3])
            if source == "ngram-cache" and len(seen) < length:
                raise ValueError("Missing candidate IDs; enable -lv 5")
            pending = source, history_size, length, seen[:length]
            seen = []
            saw_drafter = True
        match = re.search(r"accepted\s+(\d+)/\s*(\d+) draft tokens\s*$", line)
        if not match:
            continue
        if pending is None:
            raise ValueError("Missing draft for acceptance line")
        source, history_size, length, candidates = pending
        pending = None
        accepted, tested = map(int, match.groups())
        if tested != length or accepted > tested:
            raise ValueError("Mismatched verification length")
        if source != "ngram-cache":
            other[source + "_verified_rounds"] += 1
            other[source + "_accepted_tokens"] += accepted
            continue
        if not len(prompt) <= history_size < len(stream):
            raise ValueError("History size incompatible with request token IDs")
        # The last unprocessed target token is present when the native lookup runs.
        frozen = stream[:history_size + 1]
        suffix = frozen[-4:]
        for i, token in enumerate(candidates):
            key = tuple(suffix[-2:])
            if i < accepted:
                status = "accepted"
                emitted_position = history_size + 1 + i
                if emitted_position < len(stream) and stream[emitted_position] != token:
                    raise ValueError("Accepted candidate differs from emitted token ID")
            elif i == accepted:
                status = "first_rejected"
            else:
                status = "after_first_rejection"
            proven = not context_can_propose(frozen, suffix)
            if proven and table.get(key) != token:
                raise ValueError("Unexplained candidate; verify fresh request, exact cache and token IDs")
            verified.append(dict(history=history_size, offset=i, key=list(key), token=token,
                                 status=status, static_only_proven=proven))
            suffix = (suffix + [token])[-4:]
    if not saw_drafter:
        raise ValueError("No draft trace found; use -lv 5 and LLAMA_TRACE=1")
    counts = Counter(r["status"] for r in verified if r["static_only_proven"])
    return {"static_only_candidates": sum(counts.values()), "static_only_by_status": dict(counts),
            "all_ngram_candidates_in_verified_rounds": len(verified), "others": dict(other),
            "final_unverified_draft": pending is not None, "details": verified}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, help_text in (("cache", "Pixel .ngram table"), ("log", "Native debug trace"),
                            ("tokens", "JSON with prompt_tokens and output_tokens"),
                            ("output", "New audit JSON file")):
        parser.add_argument("--" + name, type=Path, required=True, help=help_text)
    args = parser.parse_args()
    try:
        ids = json.loads(args.tokens.read_text(encoding="utf-8-sig"))
        with args.log.open(encoding="utf-8", errors="replace") as log:
            result = analyze(log, ids["prompt_tokens"], ids["output_tokens"], read_cache(args.cache))
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(result, out, indent=2)
            out.write("\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
