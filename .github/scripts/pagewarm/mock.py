"""OpenAI-style upstream: one chunk per 20 ms for `max_tokens` chunks (default 400). argv: PORT"""

import http.server, json, sys, time


class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):
        b = json.dumps({"object": "list", "data": [{"id": "mock", "object": "model"}]}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        n = (
            json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}").get(
                "max_tokens"
            )
            or 400
        )
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            for i in range(n):
                d = {
                    "id": "x",
                    "object": "chat.completion.chunk",
                    "model": "mock",
                    "choices": [
                        {"index": 0, "delta": {"content": f"w{i} "}, "finish_reason": None}
                    ],
                }
                self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n")
                self.wfile.flush()
                time.sleep(0.02)
            d = {
                "id": "x",
                "object": "chat.completion.chunk",
                "model": "mock",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\ndata: [DONE]\n\n")
        except OSError:
            pass


http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
