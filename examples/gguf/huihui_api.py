"""OpenAI-compatible loopback gateway for Huihui's automatically compacted chat."""

import argparse
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from urllib.error import HTTPError, URLError

from compact_context import CompactError, prepare_chat
from huihui_backend import Backend, BackendError


MAX_BODY_BYTES = 32 * 1024 * 1024
CONTEXT_HEADERS = {
    "original_tokens": "X-Context-Original-Tokens",
    "final_tokens": "X-Context-Final-Tokens",
    "reserved_tokens": "X-Context-Reserved-Tokens",
}


class ChatHandler(BaseHTTPRequestHandler):
    # Closing each response also frames streamed responses with no Content-Length.
    protocol_version = "HTTP/1.0"

    def log_message(self, format, *args):
        # Chat URLs, credentials and payloads are not recorded.
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(60)

    def problem(self, status, message, code):
        error_type = "server_error" if status >= 500 else "invalid_request_error"
        data = json.dumps({"error": {"message": message, "type": error_type, "code": code}},
                          ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            self.close_connection = True

    def read_body(self):
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") or not lengths:
            self.problem(411, "A Content-Length request header is required.", "length_required")
            return None
        length = lengths[0]
        if len(lengths) != 1 or not length.isascii() or not length.isdecimal():
            self.problem(400, "Invalid Content-Length.", "invalid_request")
            return None
        if len(length) > 12 or int(length) > MAX_BODY_BYTES:
            self.problem(413, f"The JSON body exceeds {MAX_BODY_BYTES} bytes.", "request_too_large")
            return None
        if self.headers.get_content_type() != "application/json":
            self.problem(415, "Set Content-Type to application/json.", "unsupported_media_type")
            return None
        try:
            data = self.rfile.read(int(length))
            if len(data) != int(length):
                raise ValueError("incomplete body")
            body = json.loads(data.decode("utf-8"))
        except TimeoutError:
            self.problem(408, "Timed out reading the JSON body.", "request_timeout")
            return None
        except OSError:
            self.close_connection = True
            return None
        except (ValueError, RecursionError):
            self.problem(400, "Expected a complete UTF-8 JSON object.", "invalid_json")
            return None
        if not isinstance(body, dict):
            self.problem(400, "Expected a JSON object.", "invalid_request")
            return None
        return body

    def do_GET(self):
        if self.path.partition("?")[0] != "/v1/models":
            self.problem(404, "Unknown API endpoint.", "not_found")
            return
        self.handle_api("/v1/models")

    def do_POST(self):
        if self.path.partition("?")[0] != "/v1/chat/completions":
            self.problem(404, "Unknown API endpoint.", "not_found")
            return
        body = self.read_body()
        if body is not None:
            self.handle_api("/v1/chat/completions", body)

    def handle_api(self, path, body=None):
        backend = self.server.backend
        meta = None
        try:
            if body is not None:
                body, meta = prepare_chat(body, backend.count_chat, backend.summarize,
                                          context_size=backend.context_size(), default_reserve=1024)
            response = backend.open(path, body)
        except HTTPError as exc:
            response = exc  # Preserve the native llama.cpp error status and payload.
        except CompactError as exc:
            self.problem(400, str(exc), getattr(exc, "code", "context_length_exceeded"))
            return
        except BackendError as exc:
            self.problem(exc.status, str(exc), "upstream_error")
            return
        except (HTTPException, URLError, OSError):
            self.problem(502, "The local Huihui server could not be reached.", "upstream_error")
            return
        with response:
            try:
                self.send_response(response.status)
                for key in ("Content-Type", "Content-Length", "Content-Encoding", "Cache-Control", "Retry-After"):
                    if response.headers.get(key) is not None:
                        self.send_header(key, response.headers[key])
                if meta and 200 <= response.status < 300:
                    self.send_header("X-Context-Compressed", str(meta["compressed"]).lower())
                    for key, header in CONTEXT_HEADERS.items():
                        self.send_header(header, str(meta[key]))
                self.send_header("Connection", "close")
                self.end_headers()
                # read1 returns currently available bytes. read(N) can buffer a whole SSE
                # exchange while waiting for N bytes, defeating streamed generation.
                read_chunk = getattr(response, "read1", response.read)
                while chunk := read_chunk(64 * 1024):
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (HTTPException, OSError):
                self.close_connection = True


def make_server(port, backend):
    server = ThreadingHTTPServer(("127.0.0.1", port), ChatHandler)
    server.backend = backend
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--upstream-port", type=int, default=8080)
    parser.add_argument("--timeout", type=float, default=600,
                        help="Upstream read timeout in seconds (default: 600).")
    args = parser.parse_args()
    if not all(1 <= port <= 65535 for port in (args.port, args.upstream_port)):
        parser.error("Ports must be in 1..65535.")
    if args.port == args.upstream_port:
        parser.error("Use different ports for the gateway and the model server.")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("The timeout must be positive and finite.")
    try:
        server = make_server(args.port, Backend(args.upstream_port, args.timeout))
    except OSError as exc:
        parser.exit(1, f"Could not start the loopback API on port {args.port}: {exc}\n")
    with server:
        print(f"Huihui API: http://127.0.0.1:{args.port}/v1 (model server: {args.upstream_port})", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
