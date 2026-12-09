"""Fit a chat request to one model slot using local, request-scoped summaries."""

import json


class CompactError(ValueError):
    def __init__(self, message, code="context_length_exceeded"):
        super().__init__(message)
        self.code = code


def _output_reserve(body, default):
    values = []
    for field in ("max_tokens", "max_completion_tokens"):
        value = body.get(field)
        if value is None:
            continue
        if type(value) is not int or (value < 1 and value != -1):
            raise CompactError(f"{field} must be a positive integer or -1.", "invalid_request_error")
        if value != -1:
            values.append(value)
    return max(values, default=default)


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(p, dict) and p.get("type") == "text"
                                         and isinstance(p.get("text"), str) for p in content):
        return "\n".join(p["text"] for p in content)
    return None


def _summarize(source, max_tokens, summarize):
    note = summarize(source, max_tokens)
    if not isinstance(note, str) or not note.strip():
        raise CompactError("The local summarizer returned no text. Reduce the request and retry.")
    return note.strip()


def _archive(messages, cut, note):
    # Emit a complete turn. Every retained raw tool call and result stays in its original turn.
    controls = [m for m in messages[:cut] if m["role"] in ("system", "developer")]
    turn = [{"role": "user", "content": "Earlier conversation (summary for reference):"},
            {"role": "assistant", "content": note}]
    return controls + turn + messages[cut:]


def _history_source(messages):
    rows = []
    for message in messages:
        if message["role"] in ("system", "developer"):
            continue
        content = message.get("content")
        if content is not None and _text(content) is None:
            raise CompactError("Older non-text content cannot be summarized by this text model.",
                               "unsupported_context_content")
        row = {k: message[k] for k in ("role", "name", "tool_calls", "tool_call_id", "function_call")
               if k in message}
        # Keep literal newlines in source documents for repeated-line folding and chunking.
        header = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
        rows.append(f"Message {header}\n" + (_text(content) or ""))
    return "\n\n".join(rows)


def _shorten_text(body, index, count, summarize, size, limit, note_budget):
    messages = body["messages"]
    message = messages[index]
    text = _text(message.get("content"))
    if text is None or len(text) < 3:
        return body, size

    def replacement(keep, note):
        head = (keep + 1) // 2
        tail_start = len(text) - (keep - head)
        content = text[:head] + "\n[Summary of the middle]\n" + note + "\n[End summary]\n" + text[tail_start:]
        if isinstance(message["content"], list):
            content = [{"type": "text", "text": content}]
        revised = {**message, "content": content}
        return {**body, "messages": messages[:index] + [revised] + messages[index + 1:]}

    # Retain both ends even if other messages alone exceed the current limit.
    minimum = min(128, max(2, limit // 8), len(text) - 1)
    fixed = count(replacement(minimum, ""))
    if fixed >= size - 1:
        return body, size
    note_budget = min(note_budget, max(1, (size - fixed) // 3))
    if fixed < limit:
        note_budget = min(note_budget, max(1, (limit - fixed) // 3))
    target = limit - note_budget - 4
    keep = minimum
    if fixed < target:
        # Token density may be quite different at the two ends. Measure trial splits.
        lo, hi = minimum, len(text)
        trial = min(hi - 1, lo + (hi - lo) * (target - fixed) // (size - fixed))
        for _ in range(8):
            if not lo < trial < hi:
                break
            if count(replacement(trial, "")) <= target:
                lo = trial
            else:
                hi = trial
            trial = (lo + hi) // 2
        keep = lo

    def summarize_middle(keep, budget):
        head = (keep + 1) // 2
        tail_start = len(text) - (keep - head)
        note = _summarize(text[head:tail_start], budget, summarize)
        revised = replacement(keep, note)
        return revised, count(revised)

    result, result_size = summarize_middle(keep, note_budget)
    if result_size > limit and fixed < limit:
        # The template can tokenize the generated note differently at the two join positions.
        # Make room using measured text counts, then summarize the entire expanded middle.
        excess = result_size - limit
        target = limit - note_budget - 2 * excess - 16
        lo, hi = minimum, keep
        for _ in range(8):
            if hi - lo <= 1 or target <= fixed:
                break
            mid = (lo + hi) // 2
            if count(replacement(mid, "")) <= target:
                lo = mid
            else:
                hi = mid
        budget = min(note_budget, max(1, limit - count(replacement(lo, "")) - 16))
        if lo < keep or budget < note_budget:
            retry, retry_size = summarize_middle(lo, budget)
            if retry_size < result_size:
                result, result_size = retry, retry_size
    if result_size < size:
        return result, result_size
    return body, size


def prepare_chat(body, count_chat, summarize, context_size=131072, default_reserve=1024):
    """Return the request to send and its token accounting, leaving the caller's data untouched.

    count_chat counts the fully rendered target request including tools. summarize accepts
    text and an output token ceiling and handles chunking for inputs larger than a slot.
    """
    if type(context_size) is not int or type(default_reserve) is not int or min(context_size, default_reserve) < 1:
        raise ValueError("context_size and default_reserve must be positive integers")
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
        raise CompactError("messages must be a nonempty array.", "invalid_request_error")
    messages = body["messages"]
    if any(not isinstance(m, dict) or not isinstance(m.get("role"), str) for m in messages):
        raise CompactError("Each message must have a role.", "invalid_request_error")
    reserve = _output_reserve(body, default_reserve)
    # A request can consume the final slot position with its last requested output ID.
    limit = context_size - reserve
    if limit < 1:
        raise CompactError(f"Output reservation of {reserve} tokens leaves no room for a prompt in {context_size}.")
    original = size = count_chat(body)
    result = body
    if size > limit:
        users = [i for i, m in enumerate(messages) if m["role"] == "user"]
        note_budget = min(512, max(1, limit // 12))
        if users:
            controls = [m for m in messages if m["role"] in ("system", "developer")]
            skeleton = {**body, "messages": controls + [{"role": "user", "content": ""}]}
            if count_chat(skeleton) > limit:
                raise CompactError(f"Protected instructions and request options alone exceed the {limit}-token input budget.")
            # Leading system messages do not constitute a completed exchange.
            first_ordinary = next((i for i, m in enumerate(messages)
                                   if m["role"] not in ("system", "developer")), len(messages))
            cuts = [i for i in users if i > first_ordinary]
            if cuts:
                lo, hi = 0, len(cuts) - 1
                while lo < hi:
                    mid = (lo + hi) // 2
                    trial = {**body, "messages": _archive(messages, cuts[mid], "")}
                    if count_chat(trial) + note_budget + 4 <= limit:
                        hi = mid
                    else:
                        lo = mid + 1
                cut = cuts[lo]
                empty = {**body, "messages": _archive(messages, cut, "")}
                fixed = count_chat(empty)
                if fixed < size - 1:
                    history_budget = min(note_budget, max(1, (size - fixed) // 3))
                    if fixed < limit:
                        history_budget = min(history_budget, max(1, limit - fixed - 4))
                    note = _summarize(_history_source(messages[:cut]), history_budget, summarize)
                    candidate = {**body, "messages": _archive(messages, cut, note)}
                    measured = count_chat(candidate)
                    if measured < size:
                        result, size = candidate, measured
        if size > limit and users:
            messages = result["messages"]
            latest = max(i for i, message in enumerate(messages) if message["role"] == "user")
            # Shrink large returned tool data in place before touching the latest user's question.
            tool_results = [i for i in range(latest + 1, len(messages))
                            if messages[i]["role"] in ("tool", "function")]
            tool_results.sort(key=lambda i: len(_text(messages[i].get("content")) or ""), reverse=True)
            for index in [*tool_results, latest]:
                result, size = _shorten_text(result, index, count_chat, summarize, size, limit, note_budget)
                if size <= limit:
                    break
        if size > limit:
            raise CompactError(f"Protected instructions, tool definitions or the current turn cannot fit "
                               f"within the {limit}-token input budget ({reserve} tokens reserved for output).")
    return result, {"original_tokens": original, "final_tokens": size, "reserved_tokens": reserve,
                    "compressed": result is not body}
