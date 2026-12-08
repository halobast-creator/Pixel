"""Rank fixed completions with a local Pixel language model."""

import argparse
import json
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

from .modeling_pixel import PixelForCausalLM


@torch.inference_mode()
def rank_candidates(model, prompt: str, candidates) -> list[tuple[str, float]]:
    """Rank suffixes by mean negative log2 probability per UTF-8 byte.

    All suffixes see the same prompt. If necessary, discard whole pixels from
    its left edge so the longest suffix can be scored in one forward pass.
    Equal scores preserve the input order.
    """
    prefix = prompt.encode("utf-8")
    if len(prefix) < 3:
        raise ValueError("The prompt needs at least three UTF-8 bytes")
    if isinstance(candidates, (str, bytes)):
        raise ValueError("choices must be a collection of strings")
    choices = list(candidates)
    if not choices or any(not isinstance(text, str) or not text for text in choices):
        raise ValueError("choices must contain at least one nonempty string and no empty entries")
    if len(set(choices)) != len(choices):
        raise ValueError("choices must be unique")

    suffixes = [text.encode("utf-8") for text in choices]
    full_pixels, remainder = divmod(len(prefix), 3)
    target_pixels = (remainder + max(map(len, suffixes)) + 2) // 3
    # The final target pixel needs a prediction but no input position.
    history_budget = model.config.max_position_embeddings - target_pixels + 1
    if history_budget < 1:
        raise ValueError("The longest choice exceeds the model's context window")
    prefix = prefix[3 * max(0, full_pixels - history_budget):]
    device = next(model.parameters()).device
    ranked = []
    was_training = model.training
    model.eval()
    try:
        for text, suffix in zip(choices, suffixes):
            data = prefix + suffix
            input_end = 3 * ((len(data) - 1) // 3)
            pixels = torch.tensor(list(data[:input_end]), dtype=torch.uint8, device=device).view(1, -1, 3)
            logits = model(pixel_values=pixels).logits[0]
            # Head c at time t-1 predicts byte c in pixel t.
            offsets = torch.arange(len(prefix), len(data), device=device)
            scores = logits[offsets // 3 - 1, offsets % 3].float()
            targets = torch.tensor(list(suffix), dtype=torch.long, device=device)
            bits_per_byte = F.cross_entropy(scores, targets).item() / math.log(2)
            if not math.isfinite(bits_per_byte):
                raise ValueError("The model produced a non-finite candidate score")
            ranked.append((text, bits_per_byte))
    finally:
        if was_training:
            model.train()
    return sorted(ranked, key=lambda pair: pair[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local Pixel checkpoint directory")
    parser.add_argument("--prompt", help="Prefix of at least three UTF-8 bytes (default: one line from stdin)")
    parser.add_argument("--choices", type=Path, required=True, help="UTF-8 JSON file containing an array of suffix strings")
    parser.add_argument("--limit", type=int, help="Maximum number of suggestions to return (default: all)")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not args.model.is_dir():
        parser.error(f"checkpoint directory does not exist: {args.model}")
    try:
        choices = json.loads(args.choices.read_text(encoding="utf-8-sig"))
        if not isinstance(choices, list):
            raise ValueError("--choices must contain a JSON array")
        prompt = args.prompt
        if prompt is None:
            if sys.stdin.isatty():
                print("Prompt: ", end="", file=sys.stderr, flush=True)
                prompt = sys.stdin.readline()
            else:
                prompt = sys.stdin.buffer.readline().decode("utf-8-sig")
            prompt = prompt.removesuffix("\n").removesuffix("\r")
        model = PixelForCausalLM.from_pretrained(args.model, local_files_only=True)
        model.to("cuda" if torch.cuda.is_available() else "cpu")
        ranked = rank_candidates(model, prompt, choices)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    suggestions = [{"text": text, "bits_per_byte": score} for text, score in ranked[:args.limit]]
    output = json.dumps({"suggestions": suggestions}, ensure_ascii=False, allow_nan=False)
    sys.stdout.buffer.write((output + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
