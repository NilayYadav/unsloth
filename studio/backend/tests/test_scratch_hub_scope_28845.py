import contextvars, http.server, json, threading, time
import pytest
import core.inference.llama_cpp as lc
from hub.utils import snapshot_reuse
from utils.utils import hub_scope, _reset_hf_sessions


@pytest.mark.parametrize("ends", [False, True])
def test_question_survives_the_end_of_the_scope(monkeypatch, ends):
    arrived = threading.Event()

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            arrived.set()
            time.sleep(3)
            body = json.dumps(
                [{"type": "file", "path": "a.gguf", "size": 3, "oid": "0" * 40,
                  "lfs": {"oid": "a" * 64, "size": 3, "pointerSize": 1}}]
            ).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    from huggingface_hub import HfApi, constants, __version__

    print("hub", __version__)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr(constants, "ENDPOINT", url)
    monkeypatch.setattr("huggingface_hub.hf_api.constants.ENDPOINT", url)
    monkeypatch.setattr(snapshot_reuse, "_remember_digests", lambda e: None)
    key = "hub|o/r|" + "a" * 40 + "|a.gguf"
    out = {}
    with hub_scope(lambda: False):
        thread = threading.Thread(
            target = contextvars.copy_context().run,
            args = (lambda: out.update(lc._ask_hub_for_checksums([key], None)),),
        )
        thread.start()
        assert arrived.wait(30)
        if not ends:
            thread.join(30)
    began = time.monotonic()
    thread.join(30)
    assert out == {key: "a" * 64}, (out, time.monotonic() - began)
