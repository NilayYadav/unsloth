# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
#
# The Claude Desktop gateway protocol (model routes, catalog shape and header
# hygiene) is adapted from Ollama
# (https://github.com/ollama/ollama, cmd/launch/claude_desktop.go,
# internal/proxy/claude_desktop.go and internal/proxy/claude_desktop_models.go), used under
# the MIT License:
#
#   MIT License
#
#   Copyright (c) Ollama
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.
#
# Adapted from Max (@maxkongerskov), unslothai/unsloth#21701 and #21878.
# Source at 768c20a9f764961fd606750292c96cddbc008eab under studio/backend:
# utils/claude_desktop.py and core/inference/anthropic_compat.py.

"""A per-session gateway for a single verified Studio model."""

import http.client
import json
import re
import secrets
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

from unsloth_cli._inference import urlopen_no_redirect

MAX_REQUEST_BODY_BYTES = 64 << 20
_BILLING_HEADER_PREFIX = "x-anthropic-billing-header:"


def _without_billing_header(text: str) -> str:
    """Each Desktop request has a different hash, breaking prompt prefix reuse."""
    if _BILLING_HEADER_PREFIX not in text:
        return text
    kept = [
        line for line in text.split("\n") if not line.lstrip().startswith(_BILLING_HEADER_PREFIX)
    ]
    return "\n".join(kept).strip("\n")


def _filter_system(payload: dict) -> None:
    system = payload.get("system")
    if isinstance(system, str):
        payload["system"] = _without_billing_header(system)
    elif isinstance(system, list):
        kept = []
        for block in system:
            if (
                isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            ):
                text = _without_billing_header(block["text"])
                if not text and block["text"]:
                    continue
                block["text"] = text
            kept.append(block)
        payload["system"] = kept


class Gateway(ThreadingHTTPServer):
    """Desktop only sees a loopback URL and a short-lived token."""

    def __init__(self, base: str, key: str, model_id: str, ready: Callable[[], bool]):
        self.base = base.rstrip("/")
        self.key = key
        self.stopped = threading.Event()
        self.model_id = model_id
        self.ready = ready
        self.token = "unsloth-claude-" + secrets.token_urlsafe(24)
        self.route = "claude-unsloth-" + secrets.token_hex(16)
        super().__init__(("127.0.0.1", 0), _GatewayHandler)
        self.base_url = f"http://127.0.0.1:{self.server_port}"
        self.worker = threading.Thread(
            target = self.serve_forever, args = (0.05,), name = "claude-gateway", daemon = True
        )

    def start(self) -> None:
        try:
            self.worker.start()
        except BaseException:
            self.server_close()
            raise

    def stop(self) -> None:
        self.stopped.set()
        if self.worker.is_alive():
            self.shutdown()
        self.server_close()


class _GatewayHandler(BaseHTTPRequestHandler):
    server: Gateway
    timeout = 30

    def log_message(self, format, *args):
        pass  # Keep request data out of the CLI terminal.

    def _send(self, status: int, data: dict) -> None:
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str) -> None:
        kind = {401: "authentication_error", 403: "permission_error", 404: "not_found_error"}
        fallback = "api_error" if status >= 500 else "invalid_request_error"
        self._send(
            status,
            {"type": "error", "error": {"type": kind.get(status, fallback), "message": message}},
        )

    def _authorized(self) -> bool:
        auth = self.headers.get("Authorization", "")
        offered = (
            auth[7:].strip() if auth[:7].lower() == "bearer " else self.headers.get("x-api-key", "")
        )
        return secrets.compare_digest(offered.encode(), self.server.token.encode())

    def _guard(self) -> bool:
        port = self.server.server_port
        if "Origin" in self.headers or self.headers.get("Host", "").lower() not in (
            f"127.0.0.1:{port}",
            f"localhost:{port}",
        ):
            self._error(403, "Local Desktop requests only.")
            return False
        if not self._authorized():
            self._error(401, "Invalid gateway key.")
            return False
        return True

    def do_GET(self):
        if not self._guard():
            return
        if self.path.split("?", 1)[0] != "/v1/models":
            self._error(404, "Unknown gateway path.")
            return
        route = self.server.route
        model = {
            "id": route,
            "type": "model",
            "display_name": self.server.model_id,
            "created_at": "2026-06-09T00:00:00Z",
        }
        self._send(200, {"data": [model], "first_id": route, "last_id": route, "has_more": False})

    def _read_body(self) -> bytes:
        # Electron can stream a request without a Content-Length.
        if "Transfer-Encoding" not in self.headers:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0:
                raise ValueError
            if length > MAX_REQUEST_BODY_BYTES:
                raise OverflowError
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError
            return body
        if (
            self.headers["Transfer-Encoding"].lower() != "chunked"
            or "Content-Length" in self.headers
        ):
            raise ValueError
        body = bytearray()
        while True:
            line = self.rfile.readline(1024)
            if not line.endswith(b"\r\n"):
                raise ValueError
            length = int(line.partition(b";")[0], 16)
            if length < 0:
                raise ValueError
            if len(body) + length > MAX_REQUEST_BODY_BYTES:
                raise OverflowError
            body.extend(self.rfile.read(length))
            if self.rfile.read(2) != b"\r\n":
                raise ValueError
            if not length:
                return bytes(body)

    def do_POST(self):
        if not self._guard():
            return
        path = self.path.split("?", 1)[0]
        if path not in ("/v1/messages", "/v1/messages/count_tokens"):
            self._error(404, "Unknown gateway path.")
            return
        try:
            payload = json.loads(self._read_body())
            if not isinstance(payload, dict):
                raise ValueError
        except OverflowError:
            self._error(413, "Claude gateway request is too large.")
            return
        except (ValueError, RecursionError):
            self._error(400, "Invalid Claude gateway request.")
            return
        if payload.get("model") not in (self.server.route, self.server.model_id):
            self._error(400, "Unknown Claude model.")
            return
        if self.server.stopped.is_set() or not self.server.ready() or self.server.stopped.is_set():
            self._error(
                503,
                "The selected model is no longer available. Check Studio and restart the Desktop session.",
            )
            return
        # A bare filename can itself be a Studio alias. Only use the reserved
        # primary name for those IDs, after checking the actual model above.
        model_id = self.server.model_id
        payload["model"] = (
            "default" if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", model_id) else model_id
        )
        _filter_system(payload)
        headers = {
            "Authorization": f"Bearer {self.server.key}",
            "Content-Type": "application/json",
            "X-Unsloth-Client": "claude-desktop",
        }
        for name in ("Anthropic-Version", "Anthropic-Beta", "User-Agent"):
            if name in self.headers:
                headers[name] = self.headers[name]
        request = urllib.request.Request(
            self.server.base + path, data = json.dumps(payload).encode(), headers = headers
        )
        try:
            response = urlopen_no_redirect(request, timeout = 1800)
        except urllib.error.HTTPError as exc:
            if 300 <= exc.code < 400:
                exc.close()
                self._error(502, "Studio redirected the gateway request.")
                return
            response = exc
        except (OSError, ValueError, http.client.HTTPException):
            self._error(502, "Studio is unavailable.")
            return
        # HTTP/1.0 closes the connection after the body. read1 relays each SSE
        # fragment as it arrives, without waiting to fill a large buffer.
        with response:
            self.send_response(response.status)
            self.send_header(
                "Content-Type", response.headers.get("Content-Type", "application/json")
            )
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while data := response.read1(65536):
                    self.wfile.write(data)
            except (OSError, http.client.HTTPException):
                self.close_connection = True
