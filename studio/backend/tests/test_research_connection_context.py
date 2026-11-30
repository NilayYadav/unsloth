# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import unquote

import httpx
import pytest

from core.inference import external_provider
from storage import providers_db
from storage import research_runs_db as research_db
from storage import studio_db

STEPS = 8
WINDOW = 4_096
MODEL = "qwen3:1.7b"


def _studio_home(path, monkeypatch) -> None:
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    # Other test modules leave a mock transport on the shared client.
    monkeypatch.setattr(external_provider, "_http_client", httpx.AsyncClient(trust_env = False))
    external_provider._served_windows.clear()
    external_provider._ollama_last_windows.clear()
    studio_db.upsert_chat_thread(
        {
            "id": "thread-1",
            "title": "Research",
            "modelType": "base",
            "modelId": MODEL,
            "createdAt": 1,
        }
    )
    studio_db.upsert_chat_message(
        {
            "id": "user-1",
            "threadId": "thread-1",
            "role": "user",
            "content": [{"type": "text", "text": "how does the pump work?"}],
            "createdAt": 2,
        }
    )


@pytest.fixture
def research_home(tmp_path, monkeypatch):
    _studio_home(tmp_path, monkeypatch)
    return tmp_path


@contextmanager
def _server(routes: dict[str, dict], required_headers: dict[str, str] | None = None):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            body = routes.get(self.path.split("?", 1)[0])
            for name, value in (required_headers or {}).items():
                if unquote(self.headers.get(name, "")) != value:
                    body = None
            raw = json.dumps(body if body is not None else {"error": "not found"}).encode()
            self.send_response(200 if body is not None else 404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def _llama_server(n_ctx: int | None) -> dict[str, dict]:
    entry = {"id": MODEL, "owned_by": "llamacpp", **({"meta": {"n_ctx": n_ctx}} if n_ctx else {})}
    return {"/v1/models": {"object": "list", "data": [entry]}, "/props": {}}


def _ollama(context_length: int) -> dict[str, dict]:
    return {
        "/api/ps": {"models": [{"name": MODEL, "model": MODEL, "context_length": context_length}]}
    }


def _web_results(step: int) -> str:
    return "\n\n---\n\n".join(
        f"Title: Result {step}-{rank}\nURL: https://example.test/{step}/{rank}\n"
        f"Snippet: web-{step}-{rank} " + "w" * 1_500
        for rank in range(5)
    )


def _conversation_context(prompt: str) -> str:
    if prompt.startswith("Conversation context JSON:\n"):
        return prompt.split("Conversation context JSON:\n", 1)[1].split("\n\nQuestion:", 1)[0]
    if prompt.startswith("Prior conversation context as JSON"):
        return prompt.split(":\n", 1)[1].split("\n\nLatest research request:", 1)[0]
    return prompt.split("<conversation_context_json>\n", 1)[1].split(
        "\n</conversation_context_json>", 1
    )[0]


def _prompt_chars(
    monkeypatch,
    provider_type: str,
    base_url: str,
    extra_headers: dict[str, str] | None = None,
    contexts: dict[str, list[str]] | None = None,
    planned: bool = True,
) -> dict[str, int]:
    from core import research_runs as worker

    providers_db.create_provider(
        id = "p1",
        provider_type = provider_type,
        display_name = "Connection",
        base_url = base_url,
        models = [MODEL],
        extra_headers = extra_headers,
    )
    supervisor = worker.ResearchSupervisor(SimpleNamespace(state = SimpleNamespace(server_port = 1)))
    research_db.create_run(
        run_id = "run-1",
        owner_subject = "alice",
        thread_id = "thread-1",
        user_message_id = "user-1",
        assistant_message_id = None,
        config = {
            "model": MODEL,
            "inferenceRequest": {
                "model": MODEL,
                "providerType": provider_type,
                "providerId": "p1",
                "externalModel": MODEL,
            },
            "ragScope": None,
            "instructions": "",
            "question": "how does the pump work?",
            "budgets": {
                "maxSteps": STEPS,
                "maxSources": 40,
                "modelTimeoutSeconds": 900,
                "toolTimeoutSeconds": 10,
            },
        },
    )
    plan = {
        "title": "Pump",
        "steps": [{"title": f"pump {step}", "query": f"pump {step}"} for step in range(STEPS)],
    }
    if planned:
        result = research_db.set_plan("run-1", plan)
        research_db.approve("run-1", result["planRevision"], result["planHash"])
    searches = iter(range(STEPS))
    longest: dict[str, int] = {}

    async def fake_stream_completion(run, messages, **kwargs):
        phase = kwargs.get("phase")
        if contexts is not None:
            contexts.setdefault(phase, []).append(messages[-1]["content"])
        chars = sum(len(message["content"]) for message in messages)
        longest[phase] = max(longest.get(phase, 0), chars)
        if phase == "planning":
            return json.dumps(plan), "", "stop", None
        if phase == "synthesis":
            return "## Findings\n\nThe pump moves water.", "", "stop", None
        return "not json", "", "stop", None

    monkeypatch.setattr(
        worker, "execute_tool", lambda *args, **kwargs: _web_results(next(searches))
    )
    monkeypatch.setattr(supervisor, "_stream_completion", fake_stream_completion)
    asyncio.run(supervisor._process(research_db.claim_next(supervisor.worker_id)))
    assert research_db.get_run("run-1")["status"] == (
        "completed" if planned else "awaiting_approval"
    )
    return longest


@pytest.mark.parametrize(
    ("provider_type", "routes", "path"),
    [
        ("llama_cpp", _llama_server(WINDOW), "/v1"),
        ("custom", _llama_server(WINDOW), "/v1"),
        ("ollama", _ollama(WINDOW), ""),
    ],
    ids = ["llama_cpp", "custom", "ollama"],
)
def test_connection_prompts_fit_the_window_its_server_reports(
    research_home, monkeypatch, provider_type, routes, path
):
    from core.research_runs import _SYNTHESIS_EVIDENCE_CHARS_PER_TOKEN

    with _server(routes) as url:
        longest = _prompt_chars(monkeypatch, provider_type, url + path)

    assert {"decision", "synthesis"} <= set(longest)
    assert max(longest.values()) / _SYNTHESIS_EVIDENCE_CHARS_PER_TOKEN <= WINDOW


def test_window_probe_sends_the_templated_headers_of_the_run(research_home, monkeypatch):
    from core.research_runs import _SYNTHESIS_EVIDENCE_CHARS_PER_TOKEN

    required = {"X-Model": MODEL, "X-Session": "research:run-1"}
    with _server(_llama_server(WINDOW), required) as url:
        longest = _prompt_chars(
            monkeypatch,
            "llama_cpp",
            url + "/v1",
            {"X-Model": "{{MODEL}}", "X-Session": "{{CHAT_SESSION_ID}}"},
        )

    assert max(longest.values()) / _SYNTHESIS_EVIDENCE_CHARS_PER_TOKEN <= WINDOW


def test_window_probe_reads_the_connection_under_its_config_guard(research_home, monkeypatch):
    import importlib

    from core import research_runs

    # The modules the probe itself uses. Other test files load private copies of routes.provider_credentials and
    # drop it from sys.modules, so `from routes import provider_credentials` could return a stale package attribute
    # whose lock table the probe never touches (every read then looked unguarded).
    provider_credentials = importlib.import_module("routes.provider_credentials")
    credential_secrets = research_runs.credential_secrets

    guarded = []
    read_key = credential_secrets.get_provider_api_key

    def guarded_read(provider_id):
        locks = [
            lock
            for per_loop in list(provider_credentials._provider_config_locks.values())
            for lock in per_loop.values()
        ]
        guarded.append(any(lock.locked() for lock in locks))
        return read_key(provider_id)

    monkeypatch.setattr(credential_secrets, "get_provider_api_key", guarded_read)
    with _server(_llama_server(WINDOW)) as url:
        _prompt_chars(monkeypatch, "llama_cpp", url + "/v1")

    assert guarded and all(guarded)


def test_connection_keeps_the_full_budget_when_its_server_reports_no_window(
    research_home, monkeypatch
):
    with _server(_llama_server(None)) as url:
        longest = _prompt_chars(monkeypatch, "llama_cpp", url + "/v1")

    assert longest["synthesis"] > 20_000


def test_hosted_connection_keeps_the_full_budget(research_home, monkeypatch):
    with _server(_llama_server(WINDOW)) as url:
        longest = _prompt_chars(monkeypatch, "openrouter", url + "/v1")

    assert longest["synthesis"] > 20_000


_HISTORY = [
    {"role": "user", "content": "old " * 1_000},
    {"role": "assistant", "content": "earlier " * 500},
    {"role": "user", "content": "Use the test date August 12."},
]


def _add_follow_up_history(history: list[dict[str, str]] = _HISTORY) -> None:
    previous = None
    for number, turn in enumerate(history):
        studio_db.upsert_chat_message(
            {
                "id": f"history-{number}",
                "threadId": "thread-1",
                "role": turn["role"],
                "content": [{"type": "text", "text": turn["content"].strip()}],
                "createdAt": number + 2,
                "parentId": previous,
            }
        )
        previous = f"history-{number}"
    studio_db.upsert_chat_message(
        {
            "id": "user-1",
            "threadId": "thread-1",
            "role": "user",
            "content": [{"type": "text", "text": "how does the pump work?"}],
            "createdAt": 5,
            "parentId": previous,
        }
    )


def _recent_turns(context: str) -> list[dict[str, str]]:
    turns = json.loads(context)
    history = [{**turn, "content": turn["content"].strip()} for turn in _HISTORY]
    assert turns == history[len(history) - len(turns) :]
    return turns


def test_research_decisions_keep_recent_complete_turns_within_the_served_window(
    research_home, monkeypatch
):
    _add_follow_up_history()
    phases = {}
    with _server(_llama_server(8_192)) as url:
        _prompt_chars(monkeypatch, "llama_cpp", url + "/v1", contexts = phases)

    first, *later = (_recent_turns(_conversation_context(p)) for p in phases["decision"])
    assert len(first) >= 2
    assert all(turns for turns in later)
    assert any(len(turns) < len(first) for turns in later)


def test_research_report_prompts_keep_the_latest_complete_turns(research_home, monkeypatch):
    _add_follow_up_history()
    phases = {}
    with _server(_llama_server(16_384)) as url:
        _prompt_chars(monkeypatch, "llama_cpp", url + "/v1", contexts = phases)

    [audit] = (_recent_turns(_conversation_context(p)) for p in phases["synthesis_audit"])
    assert audit
    for prompt in phases["synthesis"]:
        _recent_turns(_conversation_context(prompt))


def test_research_planning_keeps_the_latest_complete_turns(research_home, monkeypatch):
    _add_follow_up_history()
    phases = {}
    with _server(_llama_server(WINDOW)) as url:
        _prompt_chars(monkeypatch, "llama_cpp", url + "/v1", contexts = phases, planned = False)

    [planning] = (_recent_turns(_conversation_context(p)) for p in phases["planning"])
    assert 0 < len(planning) < len(_HISTORY)


def test_research_decisions_give_history_they_cannot_fit_to_evidence(research_home, monkeypatch):
    _add_follow_up_history([{"role": "assistant", "content": "pump " * 800}])
    with_history = {}
    with _server(_llama_server(8_192)) as url:
        _prompt_chars(monkeypatch, "llama_cpp", url + "/v1", contexts = with_history)
    _studio_home(research_home / "without-history", monkeypatch)
    without_history = {}
    with _server(_llama_server(8_192)) as url:
        _prompt_chars(monkeypatch, "llama_cpp", url + "/v1", contexts = without_history)

    dropped = [
        position
        for position, prompt in enumerate(with_history["decision"])
        if _conversation_context(prompt) == "[]"
    ]
    assert dropped
    for position in dropped:
        assert with_history["decision"][position] == without_history["decision"][position]
