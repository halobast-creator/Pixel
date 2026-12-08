"""Continue Japanese prose one Unicode character at a time with a local model bundle."""

import argparse
from importlib.metadata import distribution
import json
import sys
from pathlib import Path
import torch

from .modeling_pixel import PixelForCausalLM
from .prose import CharNGram, generate_prose


def default_bundle_path():
    """Locate the example model in a checkout, or its data files in a wheel installation."""
    source = Path(__file__).resolve().parents[1] / "examples" / "japanese_prose" / "model"
    if (source / "settings.json").is_file():
        return source
    package = distribution("pixel-tf")
    suffix = ("share", "pixel-tf", "japanese_prose", "settings.json")
    for item in package.files or ():
        if item.parts[-len(suffix):] == suffix:
            return Path(package.locate_file(item)).resolve().parent
    raise FileNotFoundError("Bundled model not found. Reinstall the Pixel wheel or pass --model PATH.")


def load_bundle(path=None):
    """Load the local Pixel weights, character counts and calibrated blend."""
    path = default_bundle_path() if path is None else Path(path)
    settings = json.loads((path / "settings.json").read_text(encoding="utf-8"))
    ngram = CharNGram.load(path / "ngram.json.gz")
    model = PixelForCausalLM.from_pretrained(path / "pixel", local_files_only=True).eval()
    return model, ngram, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Local prose model directory (default: installed model)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prompt", help="Text to continue (default: one line from stdin)")
    modes.add_argument("--interactive", action="store_true", help="Keep the model loaded; an empty line exits")
    parser.add_argument("--max-chars", type=int, default=8, help="Number of new Unicode characters")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 for greedy, positive for sampling")
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed")
    parser.add_argument("--suffix-only", action="store_true", help="Print only the new text")
    args = parser.parse_args()
    if not 0 <= args.max_chars <= 4096 or not 0 <= args.temperature < float("inf"):
        parser.error("--max-chars must be in [0, 4096] and --temperature must be nonnegative and finite")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    try:
        model, ngram, settings = load_bundle(args.model)
        while True:
            prompt = args.prompt
            if prompt is None:
                if sys.stdin.isatty():
                    print("文章を入力してください。", end=" ", file=sys.stderr, flush=True)
                    line = sys.stdin.readline()
                else:
                    line = sys.stdin.buffer.readline().decode("utf-8-sig")
                prompt = line.rstrip("\r\n")
                if not line or (args.interactive and not prompt):
                    return
            result = generate_prose(model, ngram, prompt, max_chars=args.max_chars,
                                    max_candidates=settings["max_candidates"], pixel_weight=settings["pixel_weight"],
                                    temperature=args.temperature, seed=args.seed)
            text = result[len(prompt):] if args.suffix_only else result
            sys.stdout.buffer.write((text + "\n").encode("utf-8"))
            sys.stdout.buffer.flush()
            if not args.interactive:
                return
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
