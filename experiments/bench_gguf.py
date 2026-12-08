"""Measure native llama-server completions on loopback with a local GGUF.

Example (run from the repository root; use paths for your installation):
    python -m experiments.bench_gguf --server /path/to/llama-server --model /models/model.gguf --output result.json --parallel 1 2 --requests 4 --n-predict 32 --repeats 3

On Windows add --dll-dir with the matching CUDA vendor DLL directory if needed.
By default the benchmark measures /completion (seed 7). With --chat it measures
/v1/chat/completions directly, including server-side chat formatting, with seed 42,
thinking disabled and native token timings. Add --system TEXT for a system message.
Both endpoints use --temperature for warm-up and measured requests (default 0).
A UTF-8 JSON array of distinct user messages can be supplied with --prompts-file FILE.
For a separate local draft GGUF use --draft-model FILE. Optional native
tuning flags follow --server-args. For manuscript correction, for example:
    --server-args --no-ui --cache-ram 0 --reasoning-budget 0 --spec-type ngram-mod --spec-ngram-mod-n-match 8 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 48
The JSON contains local model paths, prompts, generated text, timing data and any
returned token IDs. Each width replays the same prompts against the same process.
Each request's normalized_decode_tps excludes the first token: (predicted_n - 1)
* 1000 / predicted_ms. Each run reports the median of available request rates.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from http.client import HTTPConnection, HTTPException
import json
import math
import os
from pathlib import Path
import socket
from statistics import median
import subprocess
from threading import Barrier
import time
from uuid import uuid4


PROMPTS = (
    "図書館で借りた本を長く大切に使う方法を二つ、日本語で説明してください。",
    "秋の朝に公園を歩く場面を日本語の短い一段落で描写してください。",
    "雨の日に家の中で楽しめる遊びを三つ、日本語で挙げてください。",
    "野菜スープを作る手順を初めての人に日本語で説明してください。",
    "星空を観察する前に用意するとよい物を、日本語で紹介してください。",
    "町の小さなパン屋の開店を知らせる文章を日本語で書いてください。",
    "机の上を整理する工夫を、具体例を添えて日本語で説明してください。",
    "旅先から友人へ送る短い絵はがきの文章を日本語で考えてください。",
)
# Permit local inference tuning without exposing network, logging, or credential flags.
TUNING_FLAGS = {
    "--spec-type", "--spec-draft-n-max", "--spec-draft-n-min", "--spec-draft-p-min",
    "--spec-draft-sampling",
    "--spec-ngram-mod-n-match", "--spec-ngram-mod-n-min", "--spec-ngram-mod-n-max",
    "-bs", "--backend-sampling", "--spec-draft-backend-sampling", "--no-spec-draft-backend-sampling",
    "-ngld", "--spec-draft-ngl", "--gpu-layers-draft", "--n-gpu-layers-draft",
    "--reasoning", "--reasoning-budget", "--cache-ram", "--no-ui",
    "--flash-attn", "-fa", "--cache-type-k", "--cache-type-v", "-ctk", "-ctv",
    "--spec-draft-type-k", "--spec-draft-type-v", "--cache-type-k-draft", "--cache-type-v-draft",
    "-ctkd", "-ctvd",
    "--batch-size", "--ubatch-size", "-b", "-ub", "--threads", "-t", "--threads-batch",
    "--fit", "--fit-target", "--no-mmap", "--mmap", "--no-warmup", "--no-kv-offload",
    "--n-cpu-moe", "--cpu-moe", "--no-context-shift", "--cont-batching", "--no-cont-batching",
}


def api(port, path, timeout, body=None):
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        conn.request("GET" if data is None else "POST", path, body=data,
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{path} returned HTTP {response.status}")
        raw = response.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024:
            raise ValueError(f"{path} response exceeds 8 MiB")
        return json.loads(raw)
    finally:
        conn.close()


@contextmanager
def local_server(args):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    alias = "bench-" + uuid4().hex
    command = [str(args.server.resolve()), "--model", str(args.model.resolve()), "--host", "127.0.0.1",
               "--port", str(port), "--alias", alias, "--parallel", str(max(args.parallel)),
               "--ctx-size", str(args.ctx_size), "--n-gpu-layers", str(args.gpu_layers)]
    if args.draft_model:
        command.extend(["-md", str(args.draft_model.resolve())])
    command.extend(args.server_args)
    env = os.environ.copy()
    if args.dll_dir:
        env["PATH"] = str(args.dll_dir.resolve()) + os.pathsep + env.get("PATH", "")
    child = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        deadline = time.monotonic() + args.startup_timeout
        while time.monotonic() < deadline:
            if child.poll() is not None:
                raise RuntimeError(f"llama-server exited during startup with code {child.returncode}")
            try:
                health = api(port, "/health", 1.0)
                if health.get("status") == "ok":
                    models = api(port, "/v1/models", 1.0)
                    if any(row.get("id") == alias for row in models.get("data", [])):
                        break
            except (OSError, HTTPException, RuntimeError, ValueError):
                pass
            time.sleep(0.2)
        else:
            raise TimeoutError("Timed out waiting for this child server's health and model alias")
        yield port
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def measured_counters(response):
    """Collect optional numeric speculation counters, excluding generation settings."""
    result = {}
    def scan(mapping, path="", relevant=False):
        for key, value in mapping.items():
            if key in ("generation_settings", "tokens"):
                continue
            tagged = relevant or any(word in key.lower() for word in ("draft", "mtp", "specul", "accept"))
            field = path + key
            if isinstance(value, dict):
                scan(value, field + ".", tagged)
            elif tagged and type(value) in (int, float) and math.isfinite(value):
                result[field] = value
    scan(response)
    return result


def prepare(user_text, args):
    if not args.chat:
        return user_text, None
    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": user_text})
    return user_text, messages


def normalized_decode_tps(timings):
    count = timings.get("predicted_n")
    duration_ms = timings.get("predicted_ms")
    if type(count) is not int or count <= 1:
        return None
    if type(duration_ms) not in (int, float) or not math.isfinite(duration_ms) or duration_ms <= 0:
        return None
    rate = (count - 1) * 1000 / duration_ms
    return rate if math.isfinite(rate) else None


def complete(port, prompt, n_predict, timeout, origin, gate, temperature=0.0):
    user_text, messages = prompt
    if messages is None:
        endpoint = "/completion"
        body = {"prompt": user_text, "n_predict": n_predict, "temperature": temperature, "seed": 7,
                "cache_prompt": False, "stream": False, "return_tokens": True}
    else:
        endpoint = "/v1/chat/completions"
        body = {"messages": messages, "max_tokens": n_predict, "temperature": temperature, "seed": 42,
                "stream": False, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False},
                "timings_per_token": True}
    gate.wait(timeout=30)
    started = time.perf_counter() - origin
    response = api(port, endpoint, timeout, body)
    ended = time.perf_counter() - origin
    timings = response.get("timings")
    if not isinstance(timings, dict):
        timings = {}
    if messages is None:
        output = response.get("content")
        generated = response.get("tokens_predicted", timings.get("predicted_n"))
        token_ids = response.get("tokens")
        details = {"rendered_prompt": user_text}
    else:
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ValueError(f"{endpoint} did not return a chat choice")
        choice = choices[0]
        message, usage = choice.get("message"), response.get("usage")
        if not isinstance(message, dict) or not isinstance(usage, dict):
            raise ValueError(f"{endpoint} did not return message and usage")
        output = message.get("content")
        generated = usage.get("completion_tokens")
        token_ids = choice.get("token_ids", response.get("token_ids", response.get("tokens")))
        details = dict(messages=messages, message=message, usage=usage, finish_reason=choice.get("finish_reason"),
                       rendered_prompt=None)
    if not isinstance(output, str):
        raise ValueError(f"{endpoint} did not return completion text")
    if type(generated) is not int or generated < 0:
        raise ValueError("llama-server did not return a generated-token count")
    return dict(prompt=user_text, output=output, **details, generated_tokens=generated, token_ids=token_ids,
                timings=timings, normalized_decode_tps=normalized_decode_tps(timings),
                speculation_counters=measured_counters(response), slot=response.get("id_slot"),
                start_s=started, end_s=ended, latency_s=ended - started)


def wave(pool, port, prompts, n_predict, timeout, origin, temperature=0.0):
    gate = Barrier(len(prompts) + 1)
    futures = [pool.submit(complete, port, prompt, n_predict, timeout, origin, gate, temperature) for prompt in prompts]
    start = time.perf_counter() - origin
    gate.wait(timeout=30)
    rows = [future.result() for future in futures]
    end = max(row["end_s"] for row in rows)
    return dict(start_s=start, end_s=end, wall_s=end - start, requests=rows)


def benchmark(port, args):
    prepared = [prepare(text, args) for text in args.prompts[:args.requests]]
    warm = [prepare(f"日本語で短く答えてください。{i + 1}の次の整数は何ですか。", args)
            for i in range(max(args.parallel))]
    origin = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(args.parallel)) as pool:
        wave(pool, port, warm, min(args.n_predict, 8), args.timeout, origin, args.temperature)
        runs = []
        for repeat in range(args.repeats):
            widths = args.parallel if repeat % 2 == 0 else reversed(args.parallel)
            for width in widths:
                groups = []
                for start in range(0, args.requests, width):
                    prompts = prepared[start:start + width]
                    groups.append(wave(pool, port, prompts, args.n_predict, args.timeout, origin, args.temperature))
                elapsed = groups[-1]["end_s"] - groups[0]["start_s"]
                rows = [row for group in groups for row in group["requests"]]
                count = sum(row["generated_tokens"] for row in rows)
                rates = [row["normalized_decode_tps"] for row in rows if row["normalized_decode_tps"] is not None]
                runs.append(dict(repeat=repeat, parallel=width, generated_tokens=count, wall_s=elapsed,
                                 tokens_per_wall_second=count / elapsed,
                                 median_normalized_decode_tps=median(rates) if rates else None, waves=groups))
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--draft-model", type=Path, help="Separate local GGUF for the native -md option")
    parser.add_argument("--output", required=True, type=Path,
                        help="JSON with per-request decode rates excluding the first token and their per-run median")
    parser.add_argument("--dll-dir", type=Path)
    parser.add_argument("--parallel", nargs="+", type=int, default=[1])
    parser.add_argument("--requests", type=int, help="Distinct prompts for each width (default: 4 built-in, or all from file)")
    parser.add_argument("--prompts-file", type=Path, help="UTF-8 JSON array of distinct user messages")
    parser.add_argument("--chat", action="store_true", help="Measure /v1/chat/completions directly (thinking disabled, seed 42)")
    parser.add_argument("--system", help="Optional system message used with --chat")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--n-predict", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature for every request (default: 0)")
    parser.add_argument("--ctx-size", type=int, default=4096, help="Total context shared across server slots")
    parser.add_argument("--gpu-layers", type=int, default=99)
    parser.add_argument("--startup-timeout", type=float, default=180)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--server-args", nargs=argparse.REMAINDER, default=[],
                        help="Pass local tuning flags last, e.g. --no-ui --cache-ram 0 --reasoning-budget 0")
    args = parser.parse_args()
    if not args.server.is_file() or not args.model.is_file() or (args.dll_dir and not args.dll_dir.is_dir()):
        parser.error("Provide an existing server executable, GGUF file and optional DLL directory")
    if args.draft_model and not args.draft_model.is_file():
        parser.error("--draft-model must be an existing GGUF file")
    if args.system and not args.chat:
        parser.error("--system requires --chat")
    args.prompts = list(PROMPTS)
    if args.prompts_file:
        try:
            args.prompts = json.loads(args.prompts_file.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as error:
            parser.error(str(error))
    if (not isinstance(args.prompts, list) or any(not isinstance(p, str) or not p.strip() for p in args.prompts)
            or len(set(args.prompts)) != len(args.prompts)):
        parser.error("Prompts must be a JSON array of distinct, nonempty strings")
    if args.requests is None:
        args.requests = len(args.prompts) if args.prompts_file else 4
    if not 1 <= min(args.parallel) <= max(args.parallel) <= args.requests <= len(args.prompts):
        parser.error("Widths must be between 1 and --requests, which must fit the available prompts")
    if len(set(args.parallel)) != len(args.parallel):
        parser.error("--parallel widths must be distinct")
    if min(args.repeats, args.n_predict, args.ctx_size) <= 0 or args.gpu_layers < 0:
        parser.error("Counts and context must be positive; GPU layers must be non-negative")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and non-negative")
    if any(not math.isfinite(v) or v <= 0 for v in (args.timeout, args.startup_timeout)):
        parser.error("Timeouts must be finite and positive")
    for arg in args.server_args:
        if arg.startswith("-") and arg.split("=", 1)[0] not in TUNING_FLAGS and not arg.lstrip("-").isdigit():
            parser.error("Unsupported local tuning flag in --server-args")
    try:
        with local_server(args) as port:
            measured_at = datetime.now(timezone.utc).isoformat()
            runs = benchmark(port, args)
        report = dict(started_at_utc=measured_at, server=str(args.server.resolve()), model=str(args.model.resolve()),
                      draft_model=str(args.draft_model.resolve()) if args.draft_model else None,
                      chat=args.chat, system_message=args.system, endpoint="/v1/chat/completions" if args.chat else "/completion",
                      model_bytes=args.model.stat().st_size, server_slots=max(args.parallel), ctx_size=args.ctx_size,
                      requested_gpu_layers=args.gpu_layers, server_args=args.server_args, widths=args.parallel,
                      prompts_per_width=args.requests, repeats=args.repeats, n_predict=args.n_predict,
                      temperature=args.temperature, seed=42 if args.chat else 7, cache_prompt=False, warmup_requests=max(args.parallel),
                      warmup_n_predict=min(args.n_predict, 8), timings_origin="seconds from benchmark start", runs=runs)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, HTTPException, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
