"""Interpolated character n-grams and Unicode decoding with an optional Pixel model."""

from functools import lru_cache
import gzip
import json
import math
import os
from pathlib import Path
import random
import tempfile

import torch


MAX_ORDER = 5
MAX_TRAIN_CHARS = 5_000_000
MAX_TRANSITIONS = 2_000_000
MAX_JSON_BYTES = 96 * 1024 * 1024
MAX_CANDIDATES = 128


def _bounded_integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}")


class CharNGram:
    """Character counts for all suffix contexts from zero through 'order'."""

    def __init__(self, order, counts):
        self.order = order
        self.counts = counts
        unigram = counts[""]
        total = sum(unigram.values())
        self._unigram = {char: count / total for char, count in unigram.items()}
        self._base_top = sorted(unigram, key=lambda char: (-unigram[char], char))[:MAX_CANDIDATES]
        self._rank = lru_cache(maxsize=512)(self._interpolate)

    @classmethod
    def train(cls, texts, order=4):
        """Train on a string or iterable of documents, resetting history at each boundary."""
        _bounded_integer(order, 0, MAX_ORDER, "order")
        counts = {}
        transitions = 0
        total = 0
        for text in [texts] if isinstance(texts, str) else texts:
            if not isinstance(text, str):
                raise ValueError("training documents must be strings")
            total += len(text)
            if total > MAX_TRAIN_CHARS:
                raise ValueError("training text exceeds character limit")
            text.encode("utf-8")  # Reject isolated surrogates.
            for i, char in enumerate(text):
                for n in range(min(i, order) + 1):
                    options = counts.setdefault(text[i - n:i], {})
                    if char not in options:
                        transitions += 1
                        if transitions > MAX_TRANSITIONS:
                            raise ValueError("n-gram transition limit exceeded")
                    options[char] = options.get(char, 0) + 1
        if not total:
            raise ValueError("training requires at least one character")
        return cls(order, counts)

    def candidates(self, history, max_candidates=32):
        """Return top characters with their full-vocabulary Witten–Bell probabilities."""
        _bounded_integer(max_candidates, 1, MAX_CANDIDATES, "max_candidates")
        context = history[-self.order:] if self.order else ""
        return list(self._rank(context, max_candidates))

    def _interpolate(self, context, limit):
        # With N observations and T distinct followers, each suffix contributes
        # count/(N+T) and passes T/(N+T) of its probability mass to shorter suffixes.
        # A character seen only at order zero cannot beat all of the base top K.
        scores = dict.fromkeys(self._base_top[:limit], 0.0)
        remaining = 1.0
        for start in range(len(context)):
            options = self.counts.get(context[start:])
            if options:
                scale = remaining / (sum(options.values()) + len(options))
                for char, count in options.items():
                    scores[char] = scores.get(char, 0.0) + scale * count
                remaining = scale * len(options)
        for char in scores:
            scores[char] += remaining * self._unigram[char]
        return tuple(sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit])

    def save(self, path):
        """Write versioned UTF-8 JSON, compressed reproducibly for a .gz path."""
        path = Path(path)
        document = {"format": "pixel-char-ngram", "version": 1, "order": self.order, "counts": self.counts}
        raw = json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(raw) > MAX_JSON_BYTES:
            raise ValueError("n-gram JSON exceeds size limit")
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temp = Path(output.name)
        try:
            with temp.open("wb") as stream:
                if path.suffix == ".gz":
                    with gzip.GzipFile(filename="", mode="wb", fileobj=stream, compresslevel=6, mtime=0) as zipped:
                        zipped.write(raw)
                else:
                    stream.write(raw)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.stat().st_size > MAX_JSON_BYTES:
            raise ValueError("n-gram file exceeds size limit")
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as stream:
            raw = stream.read(MAX_JSON_BYTES + 1)
        if len(raw) > MAX_JSON_BYTES:
            raise ValueError("expanded n-gram JSON exceeds size limit")
        document = json.loads(raw.decode("utf-8"))
        if not isinstance(document, dict) or document.get("format") != "pixel-char-ngram" or document.get("version") != 1:
            raise ValueError("unsupported n-gram format")
        order = document.get("order")
        _bounded_integer(order, 0, MAX_ORDER, "order")
        counts = document.get("counts")
        if not isinstance(counts, dict) or not counts.get(""):
            raise ValueError("missing zero-order n-gram distribution")
        transitions = 0
        for context, options in counts.items():
            if len(context) > order or not isinstance(options, dict) or not options:
                raise ValueError("invalid n-gram context")
            context.encode("utf-8")
            transitions += len(options)
            if transitions > MAX_TRANSITIONS:
                raise ValueError("n-gram transition limit exceeded")
            for char, count in options.items():
                if len(char) != 1:
                    raise ValueError("n-gram targets must be single characters")
                char.encode("utf-8")
                if char not in counts[""]:
                    raise ValueError("n-gram target is missing from zero-order counts")
                _bounded_integer(count, 1, MAX_TRAIN_CHARS, "character count")
        return cls(order, counts)


def _pixel_char_logprobs(model, prefix, chars):
    """Score each UTF-8 character under the parallel byte heads, using shared contexts."""
    limit = model.config.max_position_embeddings
    end = len(prefix) - len(prefix) % 3
    history = prefix[max(0, end - 3 * limit):end]
    partial = prefix[end:]
    device = next(model.parameters()).device
    context = torch.tensor(list(history), dtype=torch.uint8, device=device).view(1, -1, 3)

    def next_byte_heads(batch):
        return model(pixel_values=batch).logits[:, -1].float().log_softmax(-1).tolist()

    first = next_byte_heads(context)[0]
    room = 3 - len(partial)
    encoded = [char.encode("utf-8") for char in chars]
    # Even a four-byte character spans at most two RGB triplets. Each distinct
    # first triplet shared by several candidates needs just one second prediction.
    extra = list(dict.fromkeys(partial + raw[:room] for raw in encoded if len(raw) > room))
    second = {}
    batch_size = max(1, 2048 // (context.shape[1] + 1))
    for start in range(0, len(extra), batch_size):
        triplets = extra[start:start + batch_size]
        tails = context.new_tensor([list(pixel) for pixel in triplets]).unsqueeze(1)
        batch = torch.cat((context.expand(len(tails), -1, -1), tails), dim=1)
        second.update(zip(triplets, next_byte_heads(batch[:, -limit:])))

    scores = []
    for raw in encoded:
        score = sum(first[len(partial) + i][b] for i, b in enumerate(raw[:room]))
        if len(raw) > room:
            heads = second[partial + raw[:room]]
            score += sum(heads[i][b] for i, b in enumerate(raw[room:]))
        scores.append(score)
    return scores


@torch.inference_mode()
def generate_prose(pixel_model, ngram, prompt, *, max_chars=64, pixel_weight=0.25,
                   max_candidates=32, temperature=0.0, seed=0):
    """Return prompt plus max_chars Unicode characters from the learned alphabet.

    Interpolated Witten–Bell n-grams supply up to max_candidates characters (1..128).
    Scores mix (1-w) * log P_ngram(char) and w * log P_pixel(UTF-8 bytes).
    With fewer than three prompt bytes, only the n-gram contributes initially.
    Zero temperature selects the highest score; positive temperature samples
    the softmax of the mixed scores with a local seeded random generator.
    """
    _bounded_integer(max_chars, 0, 4096, "max_chars")
    _bounded_integer(max_candidates, 1, MAX_CANDIDATES, "max_candidates")
    if not 0 <= pixel_weight <= 1 or not math.isfinite(temperature) or temperature < 0:
        raise ValueError("pixel_weight must be in [0,1] and temperature must be finite and non-negative")
    if pixel_weight and pixel_model is None:
        raise ValueError("positive pixel_weight requires a Pixel model")
    raw = prompt.encode("utf-8")
    history = prompt[-ngram.order:] if ngram.order else ""
    rng = random.Random(seed)
    output = []
    was_training = pixel_model.training if pixel_weight else False
    if pixel_weight:
        pixel_model.eval()
    try:
        for _ in range(max_chars):
            options = ngram.candidates(history, max_candidates)
            chars = [char for char, _ in options]
            if len(options) == 1:
                char = chars[0]
            else:
                scores = [math.log(prob) for _, prob in options]
                if pixel_weight and len(raw) >= 3:
                    neural = _pixel_char_logprobs(pixel_model, raw, chars)
                    scores = [(1 - pixel_weight) * a + pixel_weight * b for a, b in zip(scores, neural)]
                    if not all(map(math.isfinite, scores)):
                        raise ValueError("Pixel returned a non-finite character score")
                best = max(scores)
                if temperature:
                    weights = [math.exp((score - best) / temperature) for score in scores]
                    char = rng.choices(chars, weights=weights)[0]
                else:
                    char = chars[scores.index(best)]
            output.append(char)
            if ngram.order:
                history = (history + char)[-ngram.order:]
            if pixel_weight:
                raw += char.encode("utf-8")
                remove = max(0, len(raw) // 3 - pixel_model.config.max_position_embeddings)
                raw = raw[3 * remove:]
    finally:
        if was_training:
            pixel_model.train()
    return prompt + "".join(output)
