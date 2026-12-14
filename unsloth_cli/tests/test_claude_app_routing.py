# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
from urllib.error import HTTPError

import pytest

import unsloth_cli.commands.start as start
from unsloth_cli.tests.test_start_app import (  # noqa: F401
    APP_KEY,
    BASE,
    CLAUDE_PROFILE,
    CLI_KEY,
    MODEL,
    _start_desktop,
    claude_app,
    studio,
)


def test_desktop_sessions_avoid_studio_aliases(claude_app, monkeypatch):
    start.ensure_studio_backend_path(seed_cache_env = False)
    from utils import model_aliases

    profile = claude_app["library"] / f"{CLAUDE_PROFILE}.json"
    names = []

    def read_profile():
        [model] = json.loads(profile.read_text())["inferenceModels"]
        assert model["labelOverride"] == MODEL["id"]
        names.append(model["name"])

    claude_app["while_running"] = read_profile
    for _ in range(2):
        result = _start_desktop()
        assert result.exit_code == 0, result.output
    assert names[0] != names[1]

    # Even an alias pointing to a saved external Connection must never get the prompt.
    target = "external::other::remote-model"
    aliases = [{"name": "claude-unsloth", "model": target}]
    monkeypatch.setattr(model_aliases, "get_model_aliases", lambda: aliases)
    routed = []

    async def route(scope, receive, send):
        routed.append(json.loads((await receive())["body"])["model"])

    async def post(name):
        async def receive():
            return {"type": "http.request", "body": json.dumps({"model": name}).encode()}

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/v1/messages",
            "headers": [(b"content-type", b"application/json")],
        }
        await model_aliases.ModelAliasMiddleware(route)(scope, receive, None)

    for name in ["claude-unsloth", *names]:
        asyncio.run(post(name))
    assert routed == [target, *names]


def test_desktop_rejects_speech_primary_with_secondary_chat(claude_app, monkeypatch):
    speech = {"id": "org/speech-GGUF", "task": "tts", "context_length": 65536}
    monkeypatch.setattr(start, "_loaded_models", lambda *args: [speech, MODEL])
    monkeypatch.setattr(
        start,
        "_model_status",
        lambda *args: {"active_model": speech["id"], "is_gguf": True, "context_length": 65536},
    )
    result = _start_desktop("--model", speech["id"])
    assert result.exit_code == 1 and "primary model" in result.output
    assert not claude_app["minted"] and not claude_app["opened"]


def test_desktop_rechecks_the_loaded_chat_matches_the_primary(claude_app, monkeypatch):
    # The model changed after selection. The old primary status must not authorize
    # borrowing context length from the new chat model.
    other = {"id": "org/other-GGUF", "context_length": 65536}
    monkeypatch.setattr(start, "_loaded_models", lambda *args: [other])
    with pytest.raises(start.typer.Exit):
        start._check_claude_app_model(BASE, CLI_KEY, MODEL)


@pytest.mark.parametrize("code", [403, 503])
def test_desktop_reports_status_failure_before_quitting(claude_app, monkeypatch, code):
    def no_status(
        base,
        key,
        model_id = None,
    ):
        raise HTTPError(f"{base}/api/inference/status", code, "Unavailable", {}, None)

    monkeypatch.setattr(start, "_model_status", no_status)
    claude_app["pids"].append(42)
    result = _start_desktop("--api-key", CLI_KEY)
    assert result.exit_code == 1 and "status" in result.output
    assert ("inference-only" in result.output) is (code == 403)
    assert CLI_KEY not in result.output
    assert not claude_app["quit"] and not claude_app["minted"] and not claude_app["opened"]


def test_desktop_stops_when_a_healthy_studio_switches_primary(claude_app, monkeypatch):
    http = start._http_json
    polls = []

    def request(method, url, token, *args, **kwargs):
        if token == APP_KEY and url.endswith("/api/inference/status"):
            polls.append(url)
            if len(polls) == 1:
                raise TimeoutError
            if len(polls) == 3:
                return {"active_model": "org/changed-GGUF"}
        return http(method, url, token, *args, **kwargs)

    expected = iter(range(3))

    def tick(seconds):
        assert len(polls) == next(expected)
        assert claude_app["opened"] and APP_KEY in claude_app["keys"]

    monkeypatch.setattr(start, "_http_json", request)
    monkeypatch.setattr(start.time, "sleep", tick)
    result = _start_desktop()
    assert result.exit_code == 1 and "no longer serving" in result.output
    assert len(polls) == 3 and APP_KEY not in claude_app["keys"]
    assert not start._app_state_path("claude").exists()
