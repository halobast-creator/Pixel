import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


# Launched as an actual child process; accepts only the loopback native API used in this benchmark.
MOCK = """
import argparse, json, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int)
parser.add_argument("--host")
parser.add_argument("--alias")
parser.add_argument("--expect-temperature", type=float)
args, _ = parser.parse_known_args()
assert args.host == "127.0.0.1"
lock = threading.Lock()
active = 0
class Handler(BaseHTTPRequestHandler):
    def reply(self, obj, status=200):
        raw = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
    def do_GET(self):
        if self.path == "/health":
            self.reply({"status": "ok"})
        elif self.path == "/v1/models":
            self.reply({"data": [{"id": args.alias}]})
        else:
            self.reply({}, 404)
    def do_POST(self):
        global active
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/chat/completions":
            expected = {"messages": d.get("messages"), "temperature": args.expect_temperature, "seed": 42,
                        "max_tokens": d.get("max_tokens"), "stream": False, "cache_prompt": False,
                        "chat_template_kwargs": {"enable_thinking": False}, "timings_per_token": True}
            if d != expected or not isinstance(d["max_tokens"], int) or not isinstance(d["messages"], list):
                self.reply({}, 400)
                return
            text = d["messages"][-1]["content"]
            reply = {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                     "usage": {"completion_tokens": 2, "prompt_tokens": 7, "total_tokens": 9}}
            if text != "計時なし":
                count = 2 if text in ("短い計時", "長い計時") else 1
                duration = 20.0 if text == "長い計時" else 10.0
                reply["timings"] = {"predicted_n": count, "predicted_ms": duration, "draft_n": 3, "draft_n_accepted": 1}
            self.reply(reply)
            return
        if (self.path != "/completion" or d["cache_prompt"] or d["temperature"] != args.expect_temperature or d["seed"] != 7 or
                d["stream"] or not d["return_tokens"]):
            self.reply({}, 400)
            return
        with lock:
            active += 1
            current = active
        time.sleep(0.04)
        with lock:
            active -= 1
        n = d["n_predict"]
        self.reply({"content": "mock", "tokens": [42]*n, "tokens_predicted": n, "id_slot": current-1,
                    "timings": {"predicted_n": n, "predicted_ms": 30.0, "draft_n": 3,
                                "draft_n_accepted": 1, "test_active": current},
                    "generation_settings": {"draft_n": 1234}})
ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
"""


@pytest.fixture
def bench_gguf(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments import bench_gguf
    return bench_gguf


@pytest.fixture
def child_and_args(tmp_path, monkeypatch, bench_gguf):
    children = []
    original = bench_gguf.subprocess.Popen
    def mock_server(command, **kwargs):
        proc = original([sys.executable, "-c", MOCK, "--expect-temperature", str(args.temperature), *command[1:]], **kwargs)
        children.append(proc)
        return proc
    monkeypatch.setattr(bench_gguf.subprocess, "Popen", mock_server)
    model = tmp_path / "fake.gguf"
    model.write_bytes(b"mock")
    args = SimpleNamespace(server=bench_gguf.Path(sys.executable), model=model, draft_model=None, parallel=[1, 2],
                           requests=2, repeats=2, n_predict=4, ctx_size=1024, gpu_layers=0,
                           startup_timeout=10, timeout=5, dll_dir=None, server_args=[], temperature=0.0)
    return children, args


@pytest.mark.parametrize("temperature", [None, 0.625])
def test_real_child_control_concurrency_and_metrics(child_and_args, tmp_path, monkeypatch, bench_gguf, temperature):
    children, args = child_and_args
    output = tmp_path / "result.json"
    args.temperature = 0.0 if temperature is None else temperature
    temperature_args = [] if temperature is None else ["--temperature", str(temperature)]
    monkeypatch.setattr(sys, "argv", ["bench", "--server", str(args.server), "--model", str(args.model),
                                     "--output", str(output), "--parallel", "1", "2", "--requests", "2",
                                     "--n-predict", "4", "--repeats", "2", "--gpu-layers", "0", *temperature_args])
    bench_gguf.main()
    assert len(children) == 1 and children[0].poll() is not None
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["warmup_requests"] == 2
    assert report["temperature"] == args.temperature
    assert (report["endpoint"], report["seed"]) == ("/completion", 7)
    assert [run["parallel"] for run in report["runs"]] == [1, 2, 2, 1]
    for run in report["runs"]:
        width = run["parallel"]
        assert run["generated_tokens"] == 8 and run["tokens_per_wall_second"] == 8 / run["wall_s"]
        rows = [r for group in run["waves"] for r in group["requests"]]
        assert [r["normalized_decode_tps"] for r in rows] == [100, 100]
        assert run["median_normalized_decode_tps"] == 100
        assert max(r["timings"]["test_active"] for r in rows) == width
        assert [r["prompt"] for r in rows] == list(bench_gguf.PROMPTS[:2])
        assert all(r["output"] == "mock" and r["token_ids"] == [42] * 4 for r in rows)
        assert all(r["speculation_counters"] == {"timings.draft_n": 3, "timings.draft_n_accepted": 1} for r in rows)


def test_error_inside_server_context_terminates_only_spawned_child(child_and_args, bench_gguf):
    children, args = child_and_args
    with pytest.raises(RuntimeError, match="mock benchmark failure"):
        with bench_gguf.local_server(args):
            assert children[0].poll() is None
            raise RuntimeError("mock benchmark failure")
    assert len(children) == 1 and children[0].poll() is not None


@pytest.mark.parametrize(("extra_prompts", "draft_layers_flag", "temperature"), [
    ([], "-ngld", None),
    (["短い計時", "長い計時", "計時なし"], "--n-gpu-layers-draft", 0.75),
])
def test_native_chat_and_local_draft_model(child_and_args, tmp_path, monkeypatch, bench_gguf,
                                          extra_prompts, draft_layers_flag, temperature):
    children, args = child_and_args
    output = tmp_path / "chat.json"
    prompts = tmp_path / "prompts.json"
    prompts.write_text(json.dumps(["こんにちは", *extra_prompts], ensure_ascii=False), encoding="utf-8")
    flags = ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-match", "8", "--spec-ngram-mod-n-min", "4",
             "--spec-ngram-mod-n-max", "48", "--no-ui", "--cache-ram", "0", "-bs", "--reasoning", "off",
             "--reasoning-budget", "-1", draft_layers_flag, "999", "--spec-draft-sampling", "probabilistic",
             "-ctk", "q8_0", "-ctv", "q8_0", "-ctkd", "q8_0", "--cache-type-v-draft", "q8_0"]
    args.temperature = 0.0 if temperature is None else temperature
    temperature_args = [] if temperature is None else ["--temperature", str(temperature)]
    monkeypatch.setattr(sys, "argv", ["bench", "--server", str(args.server), "--model", str(args.model),
                                     "--output", str(output), "--prompts-file", str(prompts), "--chat",
                                     "--system", "簡潔に。", "--draft-model", str(args.model),
                                     *temperature_args, "--server-args", *flags])
    bench_gguf.main()
    report = json.loads(output.read_text(encoding="utf-8"))
    run, = report["runs"]
    rows = [r for group in run["waves"] for r in group["requests"]]
    row = rows[0]
    if extra_prompts:
        assert [r["normalized_decode_tps"] for r in rows] == [None, 100, 50, None]
        assert run["median_normalized_decode_tps"] == 75
        assert rows[-1]["timings"] == {} and rows[-1]["generated_tokens"] == 2
    else:
        assert row["normalized_decode_tps"] is None and run["median_normalized_decode_tps"] is None
    assert row["prompt"] == "こんにちは"
    assert (report["endpoint"], report["seed"]) == ("/v1/chat/completions", 42)
    assert report["temperature"] == args.temperature
    assert row["messages"] == [{"role": "system", "content": "簡潔に。"}, {"role": "user", "content": "こんにちは"}]
    assert row["rendered_prompt"] is None and row["token_ids"] is None
    assert row["output"] == row["message"]["content"] == "こんにちは"
    assert row["finish_reason"] == "stop"
    assert row["generated_tokens"] == row["usage"]["completion_tokens"] == 2
    assert run["generated_tokens"] == 2 * len(rows)
    assert row["timings"]["predicted_n"] == 1
    assert row["speculation_counters"] == {"timings.draft_n": 3, "timings.draft_n_accepted": 1}
    assert report["draft_model"] == str(args.model.resolve())
    assert "-md" in children[0].args
    assert report["server_args"] == flags
    assert children[0].args[-len(flags):] == flags


@pytest.mark.parametrize("value", ["-0.1", "nan", "inf"])
def test_rejects_invalid_temperature(child_and_args, tmp_path, monkeypatch, bench_gguf, value, capsys):
    children, args = child_and_args
    monkeypatch.setattr(sys, "argv", ["bench", "--server", str(args.server), "--model", str(args.model),
                                     "--output", str(tmp_path / "out.json"), "--temperature", value])
    with pytest.raises(SystemExit) as error:
        bench_gguf.main()
    assert error.value.code == 2 and "--temperature must be finite and non-negative" in capsys.readouterr().err
    assert not children
