"""Short, whole-suggestion completions at the cursor in a local document."""

import unicodedata

from .prose import generate_prose


_HISTORY_WINDOW = 8192
_MAX_COPY = 8
_MAX_GENERATED = 3
_SENTENCE_END = "。！？.!?．"


def _previous_continuation(prefix):
    """Find the longest earlier suffix match with at least two observed following characters."""
    recent = prefix
    low, high = 4, (len(recent) - 2) // 2
    continuation = ""
    while low <= high:
        size = (low + high) // 2
        current_start = len(recent) - size
        # Reserve two characters between the earlier match and the current one.
        previous = recent.rfind(recent[-size:], 0, current_start - 2)
        if previous < 0:
            high = size - 1
        else:
            after = previous + size
            continuation = recent[after:min(after + _MAX_COPY, current_start)]
            low = size + 1
    return continuation


def _short_suffix(prefix, candidate):
    suffix = ""
    for char in candidate:
        if char in _SENTENCE_END:
            suffix += char
            break
        if unicodedata.category(char)[0] in "CPSZ":
            break
        suffix += char
        tail = prefix[-2 * _MAX_COPY:] + suffix
        if tail.endswith(char * 3):
            suffix = suffix[:-2]
            break
        sizes = range(2, min(_MAX_COPY, len(tail) // 2) + 1)
        repeated = next((size for size in sizes if tail[-size:] == tail[-2 * size:-size]), 0)
        if repeated:
            suffix = suffix[:-repeated]
            break
    return suffix if len(suffix) >= 2 else ""


def draft_suggestion(model, ngram, settings, prefix, *, use_history=True):
    """Return a suffix for whole-Tab acceptance, or an empty string to abstain.

    Only text before the cursor is accepted. A previous match of at least four
    characters can supply up to eight characters. Otherwise the local model
    supplies up to three with greedy decoding. Both paths stop at sentence
    endings, spaces, symbols, control characters or a repeated sequence.
    """
    if not isinstance(prefix, str):
        raise TypeError("prefix must be a string")
    # Use the same bounded document prefix for retrieval, Pixel alignment, and replay.
    prefix = prefix[-_HISTORY_WINDOW:]
    if len(prefix) < 2 or any(c in "\r\n" for c in prefix[-2:]):
        return ""
    if prefix[-1].isspace() or prefix[-1] in _SENTENCE_END:
        return ""
    if use_history:
        suffix = _short_suffix(prefix, _previous_continuation(prefix))
        if suffix:
            return suffix
    result = generate_prose(
        model, ngram, prefix, max_chars=_MAX_GENERATED, temperature=0.0,
        max_candidates=settings["max_candidates"], pixel_weight=settings["pixel_weight"],
    )
    if not isinstance(result, str) or not result.startswith(prefix):
        return ""
    return _short_suffix(prefix, result[len(prefix):len(prefix) + _MAX_GENERATED])
