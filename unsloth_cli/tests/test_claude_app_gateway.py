# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from unsloth_cli._claude_desktop_gateway import Gateway, MAX_REQUEST_BODY_BYTES


@pytest.fixture
def gateway():
    received = []
    release = threading.Event()

    class Studio(BaseHTTPRequestHandler):
        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, self.headers, data))
            status = data.get("status", 200)
            self.send_response(status)
            if status == 307:
                self.send_header("Location", "/redirected")
            stream = data.get("stream")
            self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
            self.end_headers()
            if stream:
                self.wfile.write(b"data: first\n\n")
                release.wait(5)
                self.wfile.write(b"data: last\n\n")
            else:
                self.wfile.write(b'{"input_tokens":17}')

    with ThreadingHTTPServer(("127.0.0.1", 0), Studio) as upstream:
        worker = threading.Thread(target = upstream.serve_forever, args = (0.02,), daemon = True)
        worker.start()
        server = Gateway(
            f"http://127.0.0.1:{upstream.server_port}", "studio-only", "org/model", lambda: True
        )
        server.start()
        try:
            yield server, received, release
        finally:
            release.set()
            server.stop()
            upstream.shutdown()
            worker.join(3)


def request(
    server,
    path = "/v1/models",
    body = None,
    headers = None,
):
    conn = http.client.HTTPConnection(*server.server_address, timeout = 3)
    try:
        conn.request(
            "GET" if body is None else "POST",
            path,
            body,
            headers if headers is not None else {"Authorization": f"Bearer {server.token}"},
            encode_chunked = isinstance(body, list),
        )
        response = conn.getresponse()
        return response.status, json.load(response)
    finally:
        conn.close()


def test_catalog_and_shutdown(gateway):
    server, received, _ = gateway
    status, data = request(server, "/v1/models?limit=1")
    assert status == 200 and data["first_id"] == data["last_id"] == server.route
    assert data["data"][0]["display_name"] == "org/model"
    assert server.key not in json.dumps(data)
    assert request(server, headers = {})[0] == 401
    assert request(server, headers = {"x-api-key": server.key})[0] == 401
    for extra in ({"Origin": "https://example.org"}, {"Host": "example.org"}):
        assert request(server, headers = {"x-api-key": server.token, **extra})[0] == 403
    assert request(server, "/api/auth/api-keys")[0] == 404
    assert request(server, "/api/inference/load", b"{}")[0] == 404
    assert not received
    server.stop()
    with pytest.raises(OSError):
        request(server)


@pytest.mark.parametrize("model,expected", [("org/model", "org/model"), ("chat.gguf", "default")])
def test_count_tokens_forwards_only_selected_model_and_allowed_headers(gateway, model, expected):
    server, received, _ = gateway
    server.model_id = model
    billing = "x-anthropic-billing-header: changes-each-turn"
    payload = {
        "model": server.route,
        "system": [
            {"type": "text", "text": billing},
            {"type": "text", "text": "keep me", "cache_control": {"type": "ephemeral"}},
        ],
        "messages": [{"role": "user", "content": billing}],
    }
    raw = json.dumps(payload).encode()
    status, data = request(
        server,
        "/v1/messages/count_tokens?beta=true",
        [raw[:8], raw[8:]],
        {"x-api-key": server.token, "Cookie": "private", "Anthropic-Version": "2023-06-01"},
    )
    assert status == 200 and data == {"input_tokens": 17}
    ((path, headers, body),) = received
    assert path == "/v1/messages/count_tokens"
    assert (
        headers["Authorization"] == "Bearer studio-only"
        and "x-api-key" not in headers
        and "Cookie" not in headers
    )
    assert headers["Anthropic-Version"] == "2023-06-01"
    assert body == {**payload, "model": expected, "system": payload["system"][1:]}


def test_stream_delivers_first_event_before_upstream_finishes(gateway):
    server, received, release = gateway
    conn = http.client.HTTPConnection(*server.server_address, timeout = 3)
    try:
        payload = {
            "model": server.route,
            "stream": True,
            "system": "x-anthropic-billing-header: 123\nkeep",
        }
        conn.request(
            "POST", "/v1/messages", json.dumps(payload), {"Authorization": f"Bearer {server.token}"}
        )
        response = conn.getresponse()
        assert response.getheader("Content-Type") == "text/event-stream"
        assert response.readline() == b"data: first\n"
        release.set()
        assert response.read().endswith(b"data: last\n\n")
        assert received[0][2]["system"] == "keep"
    finally:
        conn.close()


def test_invalid_requests_and_unavailable_model_never_reach_studio(gateway):
    server, received, _ = gateway
    for body in (b"[]", b"{", b'{"model":"other"}'):
        assert request(server, "/v1/messages", body)[0] == 400
    for length, expected in (("-1", 400), ("oops", 400), (str(MAX_REQUEST_BODY_BYTES + 1), 413)):
        assert (
            request(
                server, "/v1/messages", b"", {"Content-Length": length, "x-api-key": server.token}
            )[0]
            == expected
        )
    server.ready = lambda: False
    assert request(server, "/v1/messages", json.dumps({"model": server.route}))[0] == 503
    assert not received


def test_upstream_errors_are_forwarded_without_following_redirects(gateway):
    server, received, _ = gateway
    for code, expected in ((429, 429), (307, 502)):
        assert (
            request(server, "/v1/messages", json.dumps({"model": server.route, "status": code}))[0]
            == expected
        )
    assert len(received) == 2
