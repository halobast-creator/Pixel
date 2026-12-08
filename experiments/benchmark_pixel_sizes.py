"""Measure warm CPU RGB-generation efficiency for two linear-input Pixel model sizes."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import torch
import transformers

from experiments.benchmark_inference import BACKENDS, REPEATS, sha, stats, timed_trials
from pixel import PixelConfig, PixelForCausalLM


REPO = Path(__file__).resolve().parents[1]
RECORDS = Path("examples/japanese_records")
INIT_SEED = 20261209
INPUT_SEED = 3107
NEW_PIXELS = 16


def parameter_hash(model):
    """Hash named raw FP32 tensors in state-dictionary order, independently of container metadata."""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(memoryview(tensor.contiguous().numpy()).cast("B"))
    return digest.hexdigest()


def measure_case(model, length, index):
    generator = torch.Generator(device="cpu").manual_seed(INPUT_SEED + index)
    pixels = torch.randint(0, 256, (1, length, 3), dtype=torch.uint8, generator=generator)
    first_output = None
    exact = True

    def generate(backend):
        return model.generate_pixels(pixels, NEW_PIXELS, greedy=True, backend=backend)

    def check_and_hash(output):
        nonlocal first_output, exact
        if output.shape != (1, length + NEW_PIXELS, 3) or not torch.equal(output[:, :length], pixels):
            raise ValueError("RGB generation changed the input prefix or output dimensions")
        if first_output is None:
            first_output = output.clone()
        else:
            exact = exact and torch.equal(first_output, output)
        return sha(output[:, length:].contiguous().numpy().tobytes())

    trials = timed_trials(generate, check_and_hash, index, BACKENDS)
    case = dict(batch=1, input_pixels=length, new_pixels=NEW_PIXELS, units=NEW_PIXELS,
                input_seed=INPUT_SEED + index, input_sha256=sha(pixels.numpy().tobytes()),
                identical=exact, trials=trials)
    case["summary"] = stats([case], "pixels")
    return case


def measure_model(model, source, lengths, start):
    model.float().cpu().eval()
    config = model.config
    params = list(model.parameters())
    cases = [measure_case(model, length, start + i) for i, length in enumerate(lengths)]
    return dict(source=source, parameters=sum(p.numel() for p in params),
                parameter_bytes=sum(p.nbytes for p in params), parameter_sha256=parameter_hash(model),
                hidden_size=config.hidden_size, layers=config.num_hidden_layers, heads=config.num_attention_heads,
                intermediate_size=config.intermediate_size, context_pixels=config.max_position_embeddings,
                input_encoding=config.input_encoding, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    checkpoint = REPO / RECORDS / "checkpoint"
    training = json.loads((REPO / RECORDS / "results.json").read_text(encoding="utf-8"))
    small = PixelForCausalLM.from_pretrained(checkpoint, local_files_only=True)
    small_source = dict(kind="trained_checkpoint", path=(RECORDS / "checkpoint").as_posix(),
                        training_report=(RECORDS / "results.json").as_posix(), seed=training["checkpoint_seed"],
                        safetensors_sha256=sha((checkpoint / "model.safetensors").read_bytes()))
    trained = measure_model(small, small_source, [3, 18, 27], 0)
    torch.manual_seed(INIT_SEED)
    default_model = PixelForCausalLM(PixelConfig())
    default_source = dict(kind="untrained_initialization", constructor="PixelForCausalLM(PixelConfig())",
                          config_source="pixel/configuration_pixel.py", seed=INIT_SEED)
    default = measure_model(default_model, default_source, [128], 3)
    models = {"japanese_records": trained, "default_untrained": default}
    exact = all(case["identical"] for item in models.values() for case in item["cases"])
    report = dict(
        task="Warmed raw RGB greedy generation on synthetic byte inputs",
        scope="Compute and output parity. The default-size model has random weights; text quality is unmeasured.",
        protocol=dict(warmup_calls_per_backend=1, measured_calls_per_backend=REPEATS,
                      order="alternating reference/optimized, rotating first backend per case and round",
                      timing="prefill and generation included; model construction, load, input creation, "
                             "warmup and output checks excluded"),
        environment=dict(python=platform.python_version(), platform=platform.platform(), cpu=platform.processor(),
                         torch=torch.__version__, transformers=transformers.__version__, device="cpu",
                         parameter_dtype="float32", input_dtype="uint8", threads=torch.get_num_threads(),
                         interop_threads=torch.get_num_interop_threads()),
        models=models, all_outputs_identical=exact,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not exact:
        raise SystemExit("Output parity failed; see trial digests in the report")


if __name__ == "__main__":
    main()
