"""Time the resident CUDA prose worker on the frozen short, near-window and long inputs."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import torch

from experiments.benchmark_cuda import compare, summarize
from experiments.benchmark_inference import select_prompts, sha
from experiments.evaluate_prose import bundle_hashes, read_works, text_hashes
from pixel.engine import PixelEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, default=Path("examples/japanese_prose/model"))
    parser.add_argument("--dev-report", type=Path, default=Path("examples/japanese_prose/evaluation/dev.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not torch.cuda.is_available():
        parser.error("A new output path and a CUDA device are required")
    works = read_works(args.data / "dev")
    dev = json.loads(args.dev_report.read_bytes())
    hashes = bundle_hashes(args.bundle)
    if (dev["split"] != "dev" or text_hashes(works) != dev["work_sha256"]
            or dev["protocol"]["bundle_sha256"] != hashes):
        parser.error("Expected the fixed development report, corpus and model")
    torch.set_num_threads(2)
    eager = PixelEngine(args.bundle, device="cuda")
    graph = PixelEngine(args.bundle, device="cuda", cuda_graphs=True)
    reference = PixelEngine(args.bundle, device="cuda", backend="reference")
    if (eager.settings["pixel_weight"] != dev["selected_weight"]
            or eager.settings["max_candidates"] != dev["protocol"]["candidate_cap"]):
        parser.error("The bundle settings differ from development selection")
    cases = select_prompts(dev["cases"], works, eager.model.config.max_position_embeddings)
    long_case = next(case for case in cases if case["bucket"] == "overflow")
    first_prompt = works[long_case["work"]][long_case["start"]:long_case["end"]]
    first_ms = {}
    for name, engine in (("eager", eager), ("graph", graph)):
        torch.cuda.synchronize()
        start = perf_counter_ns()
        suffix = engine.complete(first_prompt, max_chars=8)
        torch.cuda.synchronize()
        first_ms[name] = (perf_counter_ns() - start) / 1e6
        if name == "eager":
            expected_first = suffix
        elif suffix != expected_first:
            raise RuntimeError("First response differs")

    for i, case in enumerate(cases):
        prompt = works[case["work"]][case["start"]:case["end"]]
        functions = {"cuda_eager": lambda: eager.complete(prompt), "cuda_graph": lambda: graph.complete(prompt)}
        trials = compare(functions, lambda s: sha(s.encode("utf-8")), i)
        expected = reference.complete(prompt)
        if len(expected) != 8 or any(t["sha256"] != sha(expected.encode("utf-8")) for t in trials):
            raise RuntimeError(f"Greedy mismatch for case {i}")
        sampled = [engine.complete(prompt, temperature=0.7, seed=42) for engine in (reference, eager, graph)]
        if len(set(sampled)) != 1:
            raise RuntimeError(f"Sampled mismatch for case {i}")
        case.update(units=8, sampled_sha256=sha(sampled[0].encode("utf-8")), trials=trials)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, bundle_sha256=hashes,
                  work_sha256=dev["work_sha256"], settings=eager.settings, first_long_request_ms=first_ms,
                  first_long_input_sha256=long_case["input_sha256"],
                  protocol="Same resident engines, synchronized host wall time. One long request per path "
                           "before the trials, eager first in the shared process. First-call times depend on this order. Then one warm-up per input and path, alternating order over "
                           "three timed repetitions per path. Eight generated Unicode characters per call. "
                           "Greedy and temperature 0.7 seed 42 checked against full-forward CUDA.",
                  overall=summarize(cases),
                  by_bucket={b: summarize([c for c in cases if c["bucket"] == b])
                             for b in ("short", "near_context", "overflow")}, cases=cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print(json.dumps(report["overall"]))


if __name__ == "__main__":
    main()
