"""Greedy UTF-8 continuations for batches of raw Pixel prompts."""

from collections import defaultdict

import torch


@torch.inference_mode()
def greedy_text_batch(model, prompts, max_new_pixels, *, backend="optimized", batch_size=8) -> list[str]:
    """Return generated suffixes, in input order, using up to batch_size prompts per forward batch.

    Match generate_text(..., greedy=True) on byte alignment, context truncation and
    UTF-8 replacement decoding. No padding pixels are introduced into the context.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(max_new_pixels) is not int or max_new_pixels < 0:
        raise ValueError("max_new_pixels must be a non-negative integer")
    if backend not in ("reference", "optimized", "auto"):
        raise ValueError("backend must be reference, optimized, or auto")
    if isinstance(prompts, (str, bytes)):
        raise TypeError("prompts must be an iterable of strings")
    prompts = list(prompts)
    if not all(isinstance(prompt, str) for prompt in prompts):
        raise TypeError("each prompt must be a string")
    suffixes = [""] * len(prompts)
    if max_new_pixels == 0 or not prompts:
        return suffixes

    limit = model.config.max_position_embeddings
    buckets = defaultdict(list)
    for i, prompt in enumerate(prompts):
        raw = prompt.encode("utf-8")
        if len(raw) < 3:
            raise ValueError(f"prompt {i} needs at least three UTF-8 bytes for generation")
        pixels, phase = divmod(len(raw), 3)
        length = min(pixels, limit)
        # The cropped window starts on a triplet boundary of the original prompt.
        window = raw[(pixels - length) * 3:]
        buckets[length, phase].append((i, window))

    device = next(model.parameters()).device
    for (length, phase), entries in buckets.items():
        width = length * 3
        for start in range(0, len(entries), batch_size):
            batch = entries[start:start + batch_size]
            packed = bytearray(b"".join(window for _, window in batch))
            data = torch.frombuffer(packed, dtype=torch.uint8).view(len(batch), width + phase).to(device)
            context = data[:, :width].reshape(len(batch), length, 3)
            if phase:
                # Complete the straddling pixel, keeping the observed channel(s) of each row.
                context = model.generate_pixels(context, 1, greedy=True, backend=backend)
                context[:, -1, :phase] = data[:, width:]
            output = model.generate_pixels(context, max_new_pixels, greedy=True, backend=backend)
            offset = width + phase
            generated = output.flatten(1)[:, offset:offset + max_new_pixels * 3]
            for (i, _), row in zip(batch, generated.tolist()):
                suffixes[i] = bytes(row).decode("utf-8", errors="replace")
    return suffixes
