from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from urllib.request import ProxyHandler, Request, build_opener

import pytest


@contextmanager
def running(server):
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture
def service(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples" / "gguf"))
    import huihui_api

    received = []
    release_second_event = threading.Event()

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def send_json(self, status, data):
            encoded = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self):
            assert self.path == "/v1/models"
            self.send_json(200, {"data": [{"id": "huihui"}]})

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append(body)
            if body.get("model") == "missing":
                self.send_json(404, {"error": {"message": "model not found", "code": "model_not_found"}})
            elif body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n')
                self.wfile.flush()
                if release_second_event.wait(5):
                    self.wfile.write(b'data: [DONE]\n\n')
            else:
                self.send_json(200, {"choices": [{"finish_reason": "tool_calls"}], "usage": {"total_tokens": 20}})

    with running(ThreadingHTTPServer(("127.0.0.1", 0), Upstream)) as upstream_port:
        class LocalBackend:
            def context_size(self):
                return 131072

            def count_chat(self, body):
                return 16

            def summarize(self, text, max_tokens):
                raise AssertionError("a short request must skip summarization")

            def open(self, path, body=None):
                raw = json.dumps(body).encode() if body is not None else None
                req = Request(f"http://127.0.0.1:{upstream_port}" + path, data=raw,
                              headers={"Content-Type": "application/json"})
                return build_opener(ProxyHandler({})).open(req, timeout=5)

        with running(huihui_api.make_server(0, LocalBackend())) as port:
            client = HTTPConnection("127.0.0.1", port, timeout=3)
            try:
                yield client, received, release_second_event
            finally:
                release_second_event.set()
                client.close()


def post(client, payload):
    client.request("POST", "/v1/chat/completions", body=json.dumps(payload).encode(),
                   headers={"Content-Type": "application/json"})
    return client.getresponse()


def test_models_and_short_chat(service):
    client, received, _ = service
    client.request("GET", "/v1/models")
    assert json.load(client.getresponse())["data"] == [{"id": "huihui"}]
    payload = {"model": "huihui", "messages": [{"role": "user", "content": "天気は？"}],
               "max_tokens": 100, "tools": [{"type": "function", "function": {"name": "weather"}}]}
    res = post(client, payload)
    assert res.status == 200
    assert res.getheader("X-Context-Compressed") == "false"
    assert res.getheader("X-Context-Original-Tokens") == res.getheader("X-Context-Final-Tokens") == "16"
    assert res.getheader("X-Context-Reserved-Tokens") == "100"
    result = json.load(res)
    assert result["choices"][0]["finish_reason"] == "tool_calls"
    assert result["usage"] == {"total_tokens": 20}
    assert received == [payload]


def test_stream_first_event_before_upstream_finishes(service):
    client, _, release = service
    res = post(client, {"messages": [{"role": "user", "content": "hello"}], "stream": True})
    assert res.getheader("Content-Type") == "text/event-stream"
    assert res.readline() == b'data: {"choices":[{"delta":{"content":"a"}}]}\n'
    release.set()
    assert res.read() == b'\ndata: [DONE]\n\n'


def test_gateway_sends_compacted_request_and_reports_its_counts(service, monkeypatch):
    import huihui_api

    client, received, _ = service
    original = {"messages": [{"role": "user", "content": "long document"}]}
    compacted = {"messages": [{"role": "user", "content": "summary"}]}

    def prepare(body, *args, **kwargs):
        assert body == original
        return compacted, dict(compressed=True, original_tokens=140000, final_tokens=1800, reserved_tokens=1024)

    monkeypatch.setattr(huihui_api, "prepare_chat", prepare)
    res = post(client, original)
    assert res.getheader("X-Context-Compressed") == "true"
    assert res.getheader("X-Context-Original-Tokens") == "140000"
    assert res.getheader("X-Context-Final-Tokens") == "1800"
    assert res.getheader("X-Context-Reserved-Tokens") == "1024"
    assert json.load(res)["usage"] == {"total_tokens": 20}
    assert received == [compacted]


def test_native_error_status_and_body_are_forwarded(service):
    client, _, _ = service
    res = post(client, {"model": "missing", "messages": [{"role": "user", "content": "hello"}]})
    assert res.status == 404
    assert json.load(res)["error"]["code"] == "model_not_found"
    assert res.getheader("X-Context-Compressed") is None


def test_size_rejected_before_reading_body(service):
    client, received, _ = service
    client.request("POST", "/v1/chat/completions", body=b"",
                   headers={"Content-Length": str(64 * 1024 * 1024), "Content-Type": "application/json"})
    res = client.getresponse()
    assert res.status == 413
    assert json.load(res)["error"]["code"] == "request_too_large"
    assert received == []
