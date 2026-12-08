"""Fit the Pixel and character models used by pixel-complete, on the train split only."""

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import torch
import transformers

from pixel import PixelConfig, PixelForCausalLM


def corpus_windows(texts, pixels):
    """Return corpus bytes and legal starts. Each window stays in one work and starts on a character."""
    contents = bytearray()
    starts = []
    for text in texts:
        data = text.encode("utf-8")
        base = len(contents)
        starts.extend(base + i for i in range(len(data) - 3 * pixels + 1)
                      if data[i] & 0xC0 != 0x80)
        contents.extend(data)
    if not starts:
        raise ValueError(f"Need at least one work with {3 * pixels} UTF-8 bytes")
    return torch.frombuffer(contents, dtype=torch.uint8), torch.tensor(starts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Parent of train/*.txt")
    parser.add_argument("--output", type=Path, required=True, help="New or empty directory")
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()
    if args.threads < 1 or args.steps < 1:
        parser.error("--steps and --threads must be positive")
    files = sorted((args.data / "train").glob("*.txt"))
    if not files:
        parser.error("No UTF-8 .txt works found in the train directory")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("--output must be empty")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    texts = [path.read_text(encoding="utf-8") for path in files]
    width, batch = 48, 24
    data, starts = corpus_windows(texts, width)
    offsets = torch.arange(3 * width)
    config = PixelConfig(hidden_size=96, num_hidden_layers=2, num_attention_heads=4,
                         intermediate_size=192, max_position_embeddings=width,
                         input_encoding="byte_embeddings")
    model = PixelForCausalLM(config).cpu().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    history = []
    started = time.monotonic()
    for step in range(1, args.steps + 1):
        # Sample characters uniformly across all eligible positions across works.
        indices = starts[torch.randint(len(starts), (batch,))]
        pixels = data[indices[:, None] + offsets].view(batch, width, 3)
        progress = step / args.steps
        scale = min(step / 50, 1.0) * (0.2 + 0.8 * (1 + math.cos(math.pi * progress)) / 2)
        optimizer.param_groups[0]["lr"] = 0.002 * scale
        optimizer.zero_grad(set_to_none=True)
        loss = model(pixel_values=pixels, labels=pixels).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 200 == 0 or step == args.steps:
            history.append(dict(step=step, train_batch_bpb=loss.item() / math.log(2)))
            print(f"step {step}/{args.steps}, batch bits/byte {history[-1]['train_batch_bpb']:.3f}", flush=True)
    model.save_pretrained(args.output / "pixel")
    from pixel.prose import CharNGram
    ngram = CharNGram.train(texts, order=4)
    ngram.save(args.output / "ngram.json.gz")

    info = dict(
        python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
        device="cpu", threads=args.threads, seed=args.seed, steps=args.steps, batch=batch, pixels=width,
        char_order=4, eligible_starts=len(starts), characters=sum(map(len, texts)),
        parameters=sum(p.numel() for p in model.parameters()), elapsed_seconds=round(time.monotonic()-started, 2),
        learning_rate=0.002, train_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        history=history,
    )
    (args.output / "training.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
