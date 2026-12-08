"""Compare the shipped Pixel checkpoint on CPU and CUDA with synchronized wall-clock timing."""

import argparse
import copy
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import torch
import transformers

from experiments.benchmark_inference import percentile, select_prompts, sha
from experiments.evaluate_prose import bundle_hashes, read_works, text_hashes
from pixel import PixelForCausalLM
from pixel.inference_cache import PixelDecoder
from pixel.prose import CharNGram, generate_prose


def compare(functions, digest, case_index):
    names = list(functions)
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    trials = []
    for repeat in range(3):
        first = (case_index + repeat) % len(names)
        for name in names[first:] + names[:first]:
            cuda = name.startswith("cuda")
            if cuda:
                torch.cuda.synchronize()
            started = perf_counter_ns()
            output = functions[name]()
            if cuda:
                torch.cuda.synchronize()
            ns = perf_counter_ns() - started
            trials.append(dict(path=name, repeat=repeat, elapsed_ns=ns, sha256=digest(output)))
    return trials


def summarize(cases):
    summary = dict(cases=len(cases), exact=sum(len({t["sha256"] for t in c["trials"]}) == 1 for c in cases))
    for name in dict.fromkeys(t["path"] for t in cases[0]["trials"]):
        samples = [(t["elapsed_ns"] / 1e6, c["units"]) for c in cases for t in c["trials"] if t["path"] == name]
        times = [ms for ms, _ in samples]
        summary[name] = dict(p50_ms=percentile(times, .50), p95_ms=percentile(times, .95), total_ms=sum(times),
                             units_per_second=sum(n for _, n in samples) * 1000 / sum(times))
    return summary


def decoder_loop(model, pixels, pack):
    """Identical eager greedy loop, varying only whether CUDA uses consolidated channel operations."""
    decoder = PixelDecoder(model, pack_cuda_channels=pack)
    state = decoder.prefill(pixels)
    output = []
    for step in range(16):
        pixel = state.logits.argmax(dim=-1).unsqueeze(1).to(pixels.dtype)
        output.append(pixel)
        if step < 15:
            state = decoder.advance(state, pixel)
    return torch.cat(output, dim=1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "data", "dev-report", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not torch.cuda.is_available():
        parser.error("A free output path and CUDA-enabled PyTorch are required")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    works = read_works(args.data / "dev")
    old = json.loads(args.dev_report.read_bytes())
    hashes = bundle_hashes(args.bundle)
    settings = json.loads((args.bundle / "settings.json").read_bytes())
    if (old["split"] != "dev" or len(old["cases"]) != 192 or text_hashes(works) != old["work_sha256"]
            or hashes != old["protocol"]["bundle_sha256"] or settings["pixel_weight"] != old["selected_weight"]
            or settings["max_candidates"] != old["protocol"]["candidate_cap"]):
        parser.error("Expected the frozen development corpus and bundle")
    cpu = PixelForCausalLM.from_pretrained(args.bundle / "pixel", local_files_only=True).cpu().float().eval()
    cuda = copy.deepcopy(cpu).cuda().eval()
    ngram = CharNGram.load(args.bundle / "ngram.json.gz")
    limit = cpu.config.max_position_embeddings
    paths = {"cpu_optimized": (cpu, "optimized"), "cuda_reference": (cuda, "reference"),
             "cuda_optimized": (cuda, "optimized")}
    prose = select_prompts(old["cases"], works, limit)
    for i, case in enumerate(prose):
        prompt = works[case["work"]][case["start"]:case["end"]]

        def complete(model, backend):
            result = generate_prose(model, ngram, prompt, max_chars=8, temperature=0,
                                    pixel_weight=settings["pixel_weight"], max_candidates=settings["max_candidates"],
                                    backend=backend)
            if not result.startswith(prompt) or len(result) != len(prompt) + 8:
                raise RuntimeError("Unexpected generated length or altered prefix")
            return result[len(prompt):]

        runs = {key: (lambda m=m, b=b: complete(m, b)) for key, (m, b) in paths.items()}
        case.update(units=8, trials=compare(runs, lambda s: sha(s.encode()), i))

    raw, ablation = [], []
    sources = old["cases"][:64]
    for batch in (1, 4, 16, 64):
        for length in (12, limit):
            buffers = [works[r["work"]][r["start"]:].encode()[:3 * length] for r in sources[:batch]]
            host = torch.tensor([list(x) for x in buffers], dtype=torch.uint8).reshape(batch, length, 3)
            device = host.cuda()
            calls = {}
            for key, (model, backend) in paths.items():
                pixels = host if key.startswith("cpu") else device
                calls[key] = lambda m=model, x=pixels, b=backend: m.generate_pixels(
                    x, max_new_pixels=16, greedy=True, backend=b)[:, length:]
            fingerprint = lambda output: sha(output.contiguous().cpu().numpy().tobytes())
            attrs = dict(batch=batch, input_pixels=length, new_pixels=16, units=batch * 16,
                         input_sha256=sha(host.numpy().tobytes()))
            raw.append(dict(**attrs, trials=compare(calls, fingerprint, len(raw))))
            variants = {"cuda_unpacked": lambda: decoder_loop(cuda, device, False),
                        "cuda_packed": lambda: decoder_loop(cuda, device, True)}
            ablation.append(dict(**attrs, trials=compare(variants, fingerprint, len(ablation))))

    def workloads(cases):
        return [dict(batch=c["batch"], input_pixels=c["input_pixels"], **summarize([c])) for c in cases]

    report = dict(
        environment=dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
                         cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                         cpu=platform.processor(), threads=torch.get_num_threads(), dtype="float32",
                         matmul_precision=torch.get_float32_matmul_precision()),
        protocol=dict(warmups_per_case=1, repeats=3, order="Rotate execution order by case and repetition.",
                      timing="Synchronized CUDA wall time, warm weights. Prose includes Python text conversion and host/device "
                             "traffic. Raw tensors start and end on their devices; verification copies are untimed. "
                             "Packing ablation includes decoder creation, 16 greedy pixels and output assembly."),
        bundle_sha256=hashes, settings=settings, dev_sha256=old["work_sha256"],
        prose=dict(summary=summarize(prose), cases=prose), raw=dict(workloads=workloads(raw), cases=raw),
        decoder_ablation=dict(workloads=workloads(ablation), cases=ablation))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps(report["prose"]["summary"]))
    if any(len({t["sha256"] for t in c["trials"]}) != 1 for c in [*prose, *raw, *ablation]):
        raise SystemExit("Output mismatch; hashes retained in report")


if __name__ == "__main__":
    main()
