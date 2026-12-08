"""Compare warmed reference and optimized Pixel inference on CPU with identical weights."""

import argparse
import hashlib
import json
import math
import platform
import random
import time
from collections import Counter
from pathlib import Path

from experiments.evaluate_prose import bundle_hashes, read_works, text_hashes


SEED = 1729
REPEATS = 3
BACKENDS = ("reference", "optimized")
RAW_BACKENDS = (*BACKENDS, "auto")
BUCKETS = ("short", "near_context", "overflow")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def select_prompts(rows, works, limit):
    """Keep the end inside a dev prompt, varying the start and end on character boundaries."""
    bounds = {"short": (4, 20, 12), "near_context": (limit - 8, limit, limit - 2),
              "overflow": (limit + 1, 2 * limit, limit + 16)}
    if limit <= 28:
        raise ValueError("The benchmark needs a context larger than 28 pixels for disjoint strata")
    pools = {(group, phase): [] for group in BUCKETS for phase in range(3)}
    for index, row in enumerate(rows):
        text = works[row["work"]]
        first = row["start"]
        last = first + len(row["prompt"])
        if text[first:last] != row["prompt"]:
            raise ValueError("Dev report does not match source text")
        best = {}
        for end in range(last, first, -1):
            nbytes = 0
            for start in range(end - 1, -1, -1):
                nbytes += len(text[start].encode())
                count, phase = divmod(nbytes, 3)
                if count > 2 * limit:
                    break
                for group, (lower, upper, target) in bounds.items():
                    if lower <= count <= upper:
                        key = group, phase
                        score = abs(count - target), last - end
                        if key not in best or score < best[key][0]:
                            best[key] = score, start, end
        for key, (_, start, end) in best.items():
            pools[key].append(dict(dev_index=index, work=row["work"], start=start, end=end))

    rng = random.Random(SEED)
    chosen = []
    taken, digests = set(), set()
    works_used = Counter()
    # Reserve rare natural byte phases first instead of inserting artificial ASCII.
    for group, phase in sorted(pools, key=lambda k: (len(pools[k]), k)):
        options = pools[group, phase]
        rng.shuffle(options)
        quota = (3, 3, 2)[phase]
        for _ in range(quota):
            options.sort(key=lambda item: works_used[item["work"]])
            for item in options:
                text = works[item["work"]][item["start"]:item["end"]]
                digest = sha(text.encode())
                if item["dev_index"] not in taken and digest not in digests:
                    taken.add(item["dev_index"])
                    digests.add(digest)
                    works_used[item["work"]] += 1
                    chosen.append(dict(**item, bucket=group, phase=phase, nbytes=len(text.encode()),
                                       input_sha256=digest))
                    break
            else:
                raise ValueError(f"Not enough distinct natural prompts for {group}, phase {phase}")
    rng.shuffle(chosen)
    return chosen


def timed_trials(invoke, digest, index, backends):
    """Warm all paths; rotate which backend leads each measured round."""
    for backend in backends:
        invoke(backend)
    trials = []
    for repeat in range(REPEATS):
        first = (index + repeat) % len(backends)
        order = backends[first:] + backends[:first]
        for backend in order:
            started = time.perf_counter_ns()
            output = invoke(backend)
            duration = time.perf_counter_ns() - started
            trials.append(dict(backend=backend, repeat=repeat, elapsed_ns=duration, output_sha256=digest(output)))
    return trials


def percentile(values, fraction):
    values = sorted(values)
    point = (len(values) - 1) * fraction
    lower = math.floor(point)
    return values[lower] + (values[math.ceil(point)] - values[lower]) * (point - lower)


def stats(cases, unit, backends=BACKENDS):
    exact = sum(len({trial["output_sha256"] for trial in case["trials"]}) == 1 for case in cases)
    result = dict(cases=len(cases), identical_cases=exact)
    for backend in backends:
        times, units = [], 0
        for case in cases:
            for trial in case["trials"]:
                if trial["backend"] == backend:
                    times.append(trial["elapsed_ns"] / 1e6)
                    units += case["units"]
        result[backend] = dict(calls=len(times), p50_ms=percentile(times, 0.5),
                               p95_ms=percentile(times, 0.95), total_ms=sum(times),
                               **{unit + "_per_second": 1000 * units / sum(times)})
    result["aggregate_speedup"] = result["reference"]["total_ms"] / result["optimized"]["total_ms"]
    return result


def memory_probe(model, pixels):
    from pixel.inference_cache import PixelDecoder

    limit = model.config.max_position_embeddings
    full = model(pixel_values=pixels[:, -limit:]).logits
    state = PixelDecoder(model).prefill(pixels)
    tensors = [part for pair in state.layers for part in pair]
    # Some K/V tensors share a larger Q/K/V backing store. Count that storage once.
    backing = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}
    return dict(reference_returned_logits_bytes=full.nbytes, decoder_returned_logits_bytes=state.logits.nbytes,
                decoder_kv_logical_bytes=sum(t.nbytes for t in tensors),
                decoder_distinct_kv_backing_bytes=sum(backing.values()))


def run_benchmark(works, rows, model, ngram, settings):
    import torch
    from pixel.prose import generate_prose

    limit = model.config.max_position_embeddings
    prompts = select_prompts(rows, works, limit)
    for index, case in enumerate(prompts):
        prompt = works[case["work"]][case["start"]:case["end"]]

        def prose(backend):
            return generate_prose(model, ngram, prompt, max_chars=8, temperature=0,
                                  pixel_weight=settings["pixel_weight"], max_candidates=settings["max_candidates"],
                                  backend=backend)

        def prose_digest(output):
            if not output.startswith(prompt) or len(output) != len(prompt) + 8:
                raise ValueError("Prose generation did not return the prompt and eight Unicode characters")
            return sha(output[len(prompt):].encode())

        case["units"] = 8
        case["trials"] = timed_trials(prose, prose_digest, index, BACKENDS)
        case["identical"] = len({t["output_sha256"] for t in case["trials"]}) == 1

    # Fixed distinct raw inputs from measured dev locations, taking real UTF-8 bytes from the beginning.
    source_rows = []
    for case in prompts:
        raw = works[case["work"]][case["start"]:].encode()
        if len(raw) >= 3 * (limit + 8):
            source_rows.append((raw, case["work"], case["start"]))
        if len(source_rows) == 4:
            break
    if len(source_rows) != 4:
        raise ValueError("Need four source excerpts for the raw batch")
    raw_cases, probes = [], []
    for batch in (1, 4):
        for length in (8, limit - 1, limit, limit + 8):
            group = source_rows[:batch]
            pixels = torch.tensor([list(raw[:3 * length]) for raw, _, _ in group], dtype=torch.uint8)
            pixels = pixels.reshape(batch, length, 3)
            probes.append(dict(batch=batch, input_pixels=length, **memory_probe(model, pixels)))
            for added in (1, 16):
                def generate(backend):
                    return model.generate_pixels(pixels, max_new_pixels=added, greedy=True, backend=backend)

                def raw_digest(output):
                    if output.shape != (batch, length + added, 3) or not torch.equal(output[:, :length], pixels):
                        raise ValueError("Raw generation changed a prefix or returned the wrong shape")
                    return sha(output[:, length:].contiguous().numpy().tobytes())

                trials = timed_trials(generate, raw_digest, len(raw_cases), RAW_BACKENDS)
                raw_cases.append(dict(batch=batch, input_pixels=length, new_pixels=added, units=batch * added,
                                      sources=[dict(work=w, start=s) for _, w, s in group],
                                      input_sha256=sha(pixels.numpy().tobytes()), trials=trials,
                                      identical=len({t["output_sha256"] for t in trials}) == 1))
    return prompts, raw_cases, probes


def main():
    import torch
    import transformers
    from pixel import PixelForCausalLM
    from pixel.prose import CharNGram

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Root containing the dev works")
    parser.add_argument("--dev-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    works = read_works(args.data / "dev")
    dev = json.loads(args.dev_report.read_bytes())
    hashes = bundle_hashes(args.bundle)
    settings = json.loads((args.bundle / "settings.json").read_bytes())
    if (dev["split"] != "dev" or len(dev["cases"]) != 192 or dev["work_sha256"] != text_hashes(works)
            or hashes != dev["protocol"]["bundle_sha256"] or settings["pixel_weight"] != dev["selected_weight"]
            or settings["max_candidates"] != dev["protocol"]["candidate_cap"]):
        parser.error("Bundle, dev works, report or decoding settings do not match")
    torch.set_num_threads(2)
    model = PixelForCausalLM.from_pretrained(args.bundle / "pixel", local_files_only=True).cpu().float().eval()
    ngram = CharNGram.load(args.bundle / "ngram.json.gz")
    with torch.inference_mode():
        prompts, raw_cases, probes = run_benchmark(works, dev["cases"], model, ngram, settings)
    raw_summary = [dict(batch=c["batch"], input_pixels=c["input_pixels"], new_pixels=c["new_pixels"],
                        **stats([c], "pixels", RAW_BACKENDS)) for c in raw_cases]
    prose = stats(prompts, "chars")
    report = dict(
        protocol=dict(seed=SEED, warmup_per_case_per_backend=1, measured_repeats=REPEATS,
                      reference="Window-cropped full forward including logits for all input positions. "
                                "Prose also recomputes the full prefix for each distinct next candidate triplet.",
                      order="Rotate backend order by case and repeat (raw includes the default auto backend). Model load, selection, "
                            "tensor construction, output hashes and separate storage probes are untimed.",
                      percentile="Inclusive linear interpolation of paired-call latencies per backend.",
                      speedup="Sum of reference times / sum of optimized times for identical work.",
                      memory="Pre-fill tensor storage only. Each distinct backing allocation referenced by K/V "
                             "views is counted once. Process peak memory and temporary workspaces are unmeasured."),
        environment=dict(python=platform.python_version(), platform=platform.platform(), cpu=platform.processor(),
                         device="cpu", dtype=str(next(model.parameters()).dtype), torch=torch.__version__,
                         transformers=transformers.__version__, threads=torch.get_num_threads(),
                         interop_threads=torch.get_num_interop_threads(), clock=time.get_clock_info("perf_counter").implementation,
                         parameters=sum(p.numel() for p in model.parameters()),
                         parameter_bytes=sum(p.nbytes for p in model.parameters())),
        settings=settings, bundle_sha256=hashes, dev_sha256=dev["work_sha256"],
        prose=dict(overall=prose, by_length={g: stats([c for c in prompts if c["bucket"] == g], "chars")
                                             for g in BUCKETS}, cases=prompts),
        raw=dict(workloads=raw_summary, cases=raw_cases, memory_probes=probes),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(prose))
    if prose["identical_cases"] != len(prompts) or any(r["identical_cases"] != 1 for r in raw_summary):
        raise SystemExit("Backend outputs differ; benchmark report includes all output hashes")


if __name__ == "__main__":
    main()
