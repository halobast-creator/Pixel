"""A reusable inference engine and a UTF-8 JSON Lines worker for local Pixel models."""

import argparse
import json
import math
from pathlib import Path
import sys
import threading
from time import perf_counter

import torch

from .complete import default_bundle_path, load_bundle
from .inference_cache import PixelDecoder, _FullWindowCudaDecoder
from .modeling_pixel import PixelForCausalLM
from .prose import generate_prose


def _length(value, name, maximum=4096):
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"{name} must be an integer between 0 and {maximum}")
    return value


class PixelEngine:
    """Load once; run independent prose or batched RGB requests with the same weights."""

    def __init__(self, model_dir=None, *, device="cpu", backend="optimized", cuda_graphs=False):
        if backend not in ("optimized", "reference"):
            raise ValueError("backend must be optimized or reference")
        path = default_bundle_path() if model_dir is None else Path(model_dir)
        if (path / "settings.json").is_file():
            model, self.ngram, self.settings = load_bundle(path)
        else:
            if not (path / "config.json").is_file():
                raise ValueError("Expected a local Pixel checkpoint or prose bundle")
            config = json.loads((path / "config.json").read_text(encoding="utf-8"))
            if config.get("model_type") != "pixel":
                raise ValueError("The checkpoint must use model_type=pixel")
            model = PixelForCausalLM.from_pretrained(path, local_files_only=True)
            self.ngram, self.settings = None, {}
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.backend = backend
        self._graph_stream = None
        self._graph_decoder = None
        if cuda_graphs and self.ngram is not None and self.device.type == "cuda" and backend == "optimized":
            self._graph_stream = torch.cuda.current_stream(self.device)
            self._graph_thread = threading.current_thread()

    def _decoder_for_request(self, model):
        device = model.position.weight.device
        if (device != self._graph_stream.device or threading.current_thread() is not self._graph_thread or
                torch.cuda.current_stream(device) != self._graph_stream or torch.is_autocast_enabled()):
            return PixelDecoder(model)
        # A persistent decoder packs a copy of the channel heads/embeddings. Rebuild both it
        # and its captured addresses after parameter replacement, movement or in-place updates.
        params = tuple(model.parameters())
        if any(p.is_inference() or p.dtype != torch.float32 for p in params):
            return PixelDecoder(model)
        weights = tuple((id(p), p.data_ptr(), p._version) for p in params)
        if (self._graph_decoder is None or self._graph_decoder.model is not model or
                self._graph_weights != weights):
            self._graph_decoder = _FullWindowCudaDecoder(model)
            self._graph_weights = weights
        return self._graph_decoder

    def complete(self, prompt, *, max_chars=8, temperature=0.0, seed=0, on_char=None):
        """Return only the generated Unicode suffix."""
        if self.ngram is None:
            raise ValueError("Prose completion requires a bundle with character counts; use pixels mode for a raw checkpoint")
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        _length(max_chars, "max_chars")
        if type(seed) is not int or type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("seed must be an integer and temperature a finite nonnegative number")
        result = generate_prose(self.model, self.ngram, prompt, max_chars=max_chars, temperature=temperature,
                                seed=seed, backend=self.backend, on_char=on_char, max_candidates=self.settings["max_candidates"],
                                pixel_weight=self.settings["pixel_weight"],
                                _decoder_factory=self._decoder_for_request if self._graph_stream is not None else None)
        return result[len(prompt):]

    def generate_text(self, prompt, *, max_new_pixels=8):
        """Return a greedy byte-model suffix, decoding invalid UTF-8 with replacements."""
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        _length(max_new_pixels, "max_new_pixels")
        result = self.model.generate_text(prompt, max_new_pixels=max_new_pixels, greedy=True, backend=self.backend)
        return result[len(prompt):]

    def generate_text_batch(self, prompts, *, max_new_pixels=8, batch_size=8):
        """Greedily generate raw UTF-8 suffixes, bucketing compatible Pixel contexts."""
        from .batch import greedy_text_batch

        _length(max_new_pixels, "max_new_pixels")
        return greedy_text_batch(self.model, prompts, max_new_pixels, backend=self.backend, batch_size=batch_size)

    @torch.inference_mode()
    def generate_pixels(self, pixel_values, *, max_new_pixels=8):
        """Greedily generate a batch of RGB suffixes, returning uint8 [batch, new_pixels, 3]."""
        _length(max_new_pixels, "max_new_pixels")
        pixels = torch.as_tensor(pixel_values, device=self.device)
        if pixels.ndim != 3 or pixels.shape[0] == 0 or pixels.shape[1] == 0 or pixels.shape[2] != 3:
            raise ValueError("pixel_values must have shape [batch, sequence, 3] with nonempty sequences")
        if pixels.dtype != torch.uint8:
            if pixels.is_complex() or pixels.dtype == torch.bool or pixels.is_floating_point():
                raise ValueError("RGB values must be integers")
            if bool(((pixels < 0) | (pixels > 255)).any()):
                raise ValueError("RGB values must be between 0 and 255")
            pixels = pixels.to(torch.uint8)
        # Discard unused prompt pixels before generation, including for long input batches.
        context = pixels[:, -self.model.config.max_position_embeddings:]
        out = self.model.generate_pixels(context, max_new_pixels=max_new_pixels, greedy=True, backend=self.backend)
        return out[:, context.shape[1]:]


def process_request(engine, request):
    if not isinstance(request, dict):
        raise ValueError("Each line must be a JSON object")
    mode = request.get("mode", "prose")
    if mode == "prose":
        keys = {"prompt", "max_chars", "temperature", "seed"}
    elif mode == "text":
        keys = {"prompt", "max_new_pixels"}
    elif mode == "text_batch":
        keys = {"prompts", "max_new_pixels", "batch_size"}
    elif mode == "pixels":
        keys = {"pixel_values", "max_new_pixels"}
    else:
        raise ValueError("mode must be prose, text, text_batch or pixels")
    if request.keys() - keys - {"id", "mode"}:
        raise ValueError("Unexpected fields for the requested mode")
    arguments = {key: request[key] for key in keys if key in request}
    if mode in ("prose", "text"):
        if "prompt" not in arguments:
            raise ValueError("Missing prompt")
        generate = engine.complete if mode == "prose" else engine.generate_text
        return {"suffix": generate(**arguments)}
    if mode == "text_batch":
        if not isinstance(arguments.get("prompts"), list):
            raise ValueError("prompts must be a JSON array of strings")
        return {"suffixes": engine.generate_text_batch(**arguments)}
    if "pixel_values" not in arguments:
        raise ValueError("Missing pixel_values")
    return {"pixels": engine.generate_pixels(**arguments).tolist()}


def run_worker(engine, source, sink):
    """Process one request per line; a rejected request does not discard the loaded model."""
    for line in source:
        request_id = None
        try:
            request = json.loads(line.decode("utf-8"))
            if isinstance(request, dict):
                request_id = request.get("id")
                if request_id is not None and type(request_id) not in (int, str):
                    request_id = None
                    raise ValueError("id must be a string, an integer or null")
            reply = {"id": request_id, "ok": True, **process_request(engine, request)}
        except (ValueError, TypeError, RuntimeError, OverflowError) as exc:
            reply = {"id": request_id, "ok": False, "error": str(exc)}
        # ASCII-escaped JSON is also UTF-8 and safely represents arbitrary request IDs.
        sink.write((json.dumps(reply, allow_nan=False) + "\n").encode("utf-8"))
        sink.flush()


def interactive(engine, max_chars):
    if engine.ngram is None:
        raise ValueError("Interactive Japanese generation needs a prose bundle")
    print("補完する文章を入力してください。空行で終了します。", file=sys.stderr, flush=True)
    while True:
        if sys.stdin.isatty():
            print("> ", end="", file=sys.stderr, flush=True)
            line = sys.stdin.readline()
        else:
            line = sys.stdin.buffer.readline().decode("utf-8-sig")
        prompt = line.rstrip("\r\n")
        if not prompt:
            return
        first = None
        started = perf_counter()

        def emit(char):
            nonlocal first
            if first is None:
                first = perf_counter()
            sys.stdout.buffer.write(char.encode("utf-8"))
            sys.stdout.buffer.flush()

        suffix = engine.complete(prompt, max_chars=max_chars, on_char=emit)
        elapsed = perf_counter() - started
        sys.stdout.buffer.write(b"\n")
        sys.stdout.buffer.flush()
        if first is not None:
            print(f"最初の1文字 {(first - started) * 1000:.1f} ms / "
                  f"{len(suffix)}文字・{len(suffix) / elapsed:.0f}文字/秒", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Prose bundle or raw local Pixel checkpoint")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2, help="CPU intra-op thread count")
    parser.add_argument("--backend", choices=("optimized", "reference"), default="optimized")
    parser.add_argument("--cuda-graphs", action="store_true", help="Reuse full-window CUDA graphs for optimized prose")
    parser.add_argument("--interactive", action="store_true", help="Stream Japanese characters as they are generated")
    parser.add_argument("--max-chars", type=int, default=16, help="Characters per interactive completion")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not 1 <= args.max_chars <= 4096:
        parser.error("--max-chars must be in [1, 4096]")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch installation")
    torch.set_num_threads(args.threads)
    try:
        engine = PixelEngine(args.model, device=args.device, backend=args.backend, cuda_graphs=args.cuda_graphs)
        if args.interactive:
            interactive(engine, args.max_chars)
            return
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    run_worker(engine, sys.stdin.buffer, sys.stdout.buffer)


if __name__ == "__main__":
    main()
