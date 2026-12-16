# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Telegram channel against a fake Bot API: pairing, replies, approvals and the poller's lifecycle."""

import asyncio
import json
import logging
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core import telegram_channel as tg
from routes import inference as inference_routes
from routes.telegram import router
from state import tool_approvals as approvals
from storage import studio_db
from utils.paths import studio_db_path

TOKEN = "123456789:" + "T" * 35
OTHER_TOKEN = "987654321:" + "U" * 35
OWNER_ID = 4242
STRANGER_ID = 777


class FakeTelegram:
    def __init__(self):
        self.updates: list[dict] = []
        self.calls: list[tuple[str, str, dict]] = []
        self.files: dict[str, bytes] = {}
        self.conflict = False
        self._update_id = 0
        self._message_id = 100

    def push(self, kind: str, body: dict) -> None:
        self._update_id += 1
        self.updates.append({"update_id": self._update_id, kind: body})

    def dm(
        self,
        user_id: int,
        text: str = "",
        username: str = "owner",
        **extra,
    ) -> None:
        self.push(
            "message",
            {
                "message_id": self._update_id + 1,
                "from": {"id": user_id, "is_bot": False, "username": username},
                "chat": {"id": user_id, "type": "private"},
                "text": text,
                **extra,
            },
        )

    def press(self, user_id: int, data: str) -> None:
        self.push(
            "callback_query", {"id": f"cb{self._update_id}", "from": {"id": user_id}, "data": data}
        )

    def sent(self, method: str = "sendMessage") -> list[dict]:
        return [params for _token, name, params in self.calls if name == method]

    def texts(self) -> list[str]:
        return [params["text"] for params in self.sent()]

    async def handle(self, request: httpx.Request) -> httpx.Response:
        parts = request.url.path.strip("/").split("/")
        if parts[0] == "file":
            return httpx.Response(200, content = self.files[parts[-1]])
        token, method = parts[0][len("bot") :], parts[1]
        params = json.loads(request.content or b"{}")
        self.calls.append((token, method, params))
        if method == "getMe":
            return _ok({"id": 1, "is_bot": True, "username": "studio_test_bot"})
        if method == "getUpdates":
            if self.conflict:
                return httpx.Response(
                    409,
                    json = {
                        "ok": False,
                        "error_code": 409,
                        "description": "Conflict: terminated by other getUpdates request",
                    },
                )
            offset = params.get("offset") or 0
            ready = [update for update in self.updates if update["update_id"] >= offset]
            if not ready:
                await asyncio.sleep(0.02)
            return _ok(ready)
        if method == "getFile":
            return _ok({"file_id": params["file_id"], "file_path": params["file_id"]})
        if method == "sendMessage":
            self._message_id += 1
            return _ok({"message_id": self._message_id, "chat": {"id": params["chat_id"]}})
        return _ok(True)


def _ok(result) -> httpx.Response:
    return httpx.Response(200, json = {"ok": True, "result": result})


def _channel(fake: FakeTelegram) -> tg.TelegramChannel:
    app = SimpleNamespace(state = SimpleNamespace())
    return tg.TelegramChannel(
        app, lambda: httpx.AsyncClient(transport = httpx.MockTransport(fake.handle))
    )


async def _until(check, timeout: float = 5.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        value = check()
        if value:
            return value
        await asyncio.sleep(0.02)
    raise AssertionError("timed out")


def _configure(token: str = TOKEN, **state) -> None:
    tg.save_token(token)

    def change(current: dict) -> None:
        current["enabled"] = True
        current.update(state)

    tg.change_state(change)


def _pair_owner() -> None:
    _configure(users = {str(OWNER_ID): {"name": "@owner", "chatId": str(OWNER_ID), "pairedAt": 1}})


class Completes:
    def __init__(self, content: str = "Hello from Studio."):
        self.content = content
        self.payloads = []

    async def __call__(self, payload, request, current_subject, *, cancel_on_disconnect):
        self.payloads.append(payload)
        return JSONResponse(
            {
                "model": "gemma-3",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": self.content}}
                ],
            }
        )


def _sse(frame: dict) -> bytes:
    return f"data: {json.dumps({'model': 'gemma-3', **frame})}\n\n".encode()


class AsksFirst:
    """Gates one terminal call on the real approval slot, then answers with the verdict."""

    def __init__(self):
        self.payload = None
        self.verdicts = []

    async def __call__(self, payload, request, current_subject, *, cancel_on_disconnect):
        self.payload = payload
        approval_id = approvals.new_approval_id()
        slot = approvals.begin_tool_decision(payload.session_id, approval_id)

        async def chunks():
            yield _sse(
                {
                    "type": "tool_start",
                    "tool_name": "terminal",
                    "tool_call_id": "call_0",
                    "arguments": {"command": "ls"},
                    "approval_id": approval_id,
                    "awaiting_confirmation": True,
                }
            )
            verdict = await asyncio.to_thread(
                approvals.wait_tool_decision, slot, approval_id, None, 10
            )
            self.verdicts.append(verdict)
            yield _sse(
                {
                    "type": "tool_end",
                    "tool_name": "terminal",
                    "tool_call_id": "call_0",
                    "result": verdict,
                }
            )
            yield _sse(
                {"choices": [{"index": 0, "delta": {"content": f"The call was {verdict}."}}]}
            )
            yield b"data: [DONE]\n\n"

        return StreamingResponse(chunks(), media_type = "text/event-stream")


async def _run(fake, body):
    channel = _channel(fake)
    await channel.reload()
    try:
        return await body(channel)
    finally:
        await channel.stop()


def test_a_stranger_gets_a_code_then_silence_and_the_owner_approves_them(monkeypatch):
    fake = FakeTelegram()
    producer = Completes()
    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", producer)
    _configure()

    async def body(channel):
        fake.dm(STRANGER_ID, "hi", username = "stranger")
        await _until(lambda: fake.texts())
        code = channel.status()["pending"][0]["code"]
        assert len(code) == 6 and code in fake.texts()[0]
        fake.dm(STRANGER_ID, "again")
        await _until(lambda: len(fake.texts()) == 2)
        assert code in fake.texts()[1]
        fake.dm(STRANGER_ID, "and again")
        fake.dm(STRANGER_ID, "still there?")
        await _until(lambda: len(fake.sent("getUpdates")) > 6)
        await asyncio.sleep(0.1)
        assert len(fake.texts()) == 2
        assert producer.payloads == []

        assert await channel.approve(code, True)
        await _until(lambda: len(fake.texts()) == 3)
        assert "Paired" in fake.texts()[2]
        status = channel.status()
        assert status["pending"] == [] and [user["id"] for user in status["users"]] == [
            str(STRANGER_ID)
        ]

        fake.dm(STRANGER_ID, "what is 2+2?", username = "stranger")
        await _until(lambda: "Hello from Studio." in fake.texts())
        assert producer.payloads[0].messages[-1].content == "what is 2+2?"

    asyncio.run(_run(fake, body))


def test_pairing_codes_are_capped_and_expire():
    state = {"users": {}, "pending": {}}
    codes = [tg.gate(state, {"id": user}, user, 0)[1] for user in (1, 2, 3)]
    assert len(set(codes)) == 3
    assert tg.gate(state, {"id": 4}, 4, 0) == ("drop", None)
    later = tg._CODE_TTL_MS + 1
    action, code = tg.gate(state, {"id": 4}, 4, later)
    assert action == "pair" and list(state["pending"]) == [code]


def test_a_denied_or_unknown_code_does_not_pair():
    fake = FakeTelegram()
    _configure()

    async def body(channel):
        fake.dm(STRANGER_ID, "hi")
        await _until(lambda: channel.status()["pending"])
        code = channel.status()["pending"][0]["code"]
        assert not await channel.approve("zzzzzz", True)
        assert await channel.approve(code, False)
        status = channel.status()
        assert status["users"] == [] and status["pending"] == []

    asyncio.run(_run(fake, body))


def test_groups_are_ignored():
    fake = FakeTelegram()
    _pair_owner()

    async def body(channel):
        fake.push(
            "message",
            {
                "message_id": 1,
                "from": {"id": STRANGER_ID, "is_bot": False},
                "chat": {"id": -100123, "type": "supergroup"},
                "text": "hello group",
            },
        )
        await _until(lambda: len(fake.sent("getUpdates")) > 3)
        assert fake.texts() == [] and channel.status()["pending"] == []

    asyncio.run(_run(fake, body))


def test_a_message_is_answered_and_saved_in_its_studio_chat(monkeypatch):
    fake = FakeTelegram()
    producer = Completes()
    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", producer)
    _pair_owner()

    async def body(channel):
        fake.dm(OWNER_ID, "first")
        await _until(lambda: fake.texts() == ["Hello from Studio."])
        assert ("sendChatAction", OWNER_ID) in [
            (name, params.get("chat_id")) for _t, name, params in fake.calls
        ]
        fake.dm(OWNER_ID, "second")
        await _until(lambda: len(fake.texts()) == 2)

    asyncio.run(_run(fake, body))
    thread_id = tg.load_state()["users"][str(OWNER_ID)]["threadId"]
    thread = studio_db.get_chat_thread(thread_id)
    assert thread["title"] == "Telegram · @owner"
    messages = studio_db.list_chat_messages(thread_id)
    assert [(m["role"], m["content"][-1]["text"]) for m in messages] == [
        ("user", "first"),
        ("assistant", "Hello from Studio."),
        ("user", "second"),
        ("assistant", "Hello from Studio."),
    ]
    assert messages[2]["parentId"] == messages[1]["id"]
    assert "scheduledTask" not in messages[1]["metadata"]
    second = producer.payloads[1]
    assert [m.role for m in second.messages] == ["system", "user", "assistant", "user"]
    assert "Telegram" in second.messages[0].content
    # Tools stay off until the owner allows them for Telegram.
    assert second.tool_choice == "none"


def test_a_long_reply_is_split_under_the_telegram_limit(monkeypatch):
    fake = FakeTelegram()
    paragraph = ("word " * 199).strip()
    reply = "\n\n".join(f"{index}: {paragraph}" for index in range(9))
    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", Completes(reply))
    _pair_owner()

    async def body(channel):
        fake.dm(OWNER_ID, "write a lot")
        await _until(lambda: len(fake.texts()) >= 3)
        await asyncio.sleep(0.1)

    asyncio.run(_run(fake, body))
    texts = fake.texts()
    assert len(texts) == 3 and all(len(text) <= tg.MESSAGE_LIMIT for text in texts)
    assert "\n\n".join(texts) == reply
    assert all("parse_mode" not in params for params in fake.sent())
    assert tg.split_text("x" * 9000) == ["x" * 4096, "x" * 4096, "x" * 808]


def test_no_loaded_model_gets_a_short_answer(monkeypatch):
    fake = FakeTelegram()

    async def refuses(payload, request, current_subject, *, cancel_on_disconnect):
        raise HTTPException(status_code = 400, detail = "No model loaded")

    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", refuses)
    _pair_owner()

    async def body(channel):
        fake.dm(OWNER_ID, "hello?")
        await _until(lambda: fake.texts())

    asyncio.run(_run(fake, body))
    assert fake.texts() == [tg._FAILURES["no_model"]]


def test_a_photo_needs_a_model_that_reads_images(monkeypatch):
    fake = FakeTelegram()
    fake.files["p1"] = b"\x89PNG fake"
    producer = Completes("A cat.")
    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", producer)
    vision = {"on": False}
    monkeypatch.setattr(tg, "_reads_images", lambda: vision["on"])
    _pair_owner()
    photo = [{"file_id": "small", "file_size": 10}, {"file_id": "p1", "file_size": 10}]

    async def body(channel):
        fake.dm(OWNER_ID, caption = "what is this?", photo = photo)
        await _until(lambda: fake.texts())
        assert "can't read images" in fake.texts()[0] and producer.payloads == []
        vision["on"] = True
        fake.dm(OWNER_ID, caption = "what is this?", photo = photo)
        await _until(lambda: "A cat." in fake.texts())

    asyncio.run(_run(fake, body))
    content = producer.payloads[0].messages[-1].content
    assert [part.type for part in content] == ["text", "image_url"]
    assert content[1].image_url.url.startswith("data:image/jpeg;base64,")
    thread_id = tg.load_state()["users"][str(OWNER_ID)]["threadId"]
    question = studio_db.list_chat_messages(thread_id)[0]
    assert question["attachments"][0]["type"] == "image"


def test_a_text_file_is_attached_and_other_files_are_refused(monkeypatch):
    fake = FakeTelegram()
    fake.files["d1"] = b"line one\nline two"
    producer = Completes("Two lines.")
    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", producer)
    _pair_owner()

    async def body(channel):
        fake.dm(
            OWNER_ID,
            document = {"file_id": "zip", "file_name": "a.zip", "mime_type": "application/zip"},
        )
        await _until(lambda: fake.texts())
        fake.dm(
            OWNER_ID,
            document = {"file_id": "d1", "file_name": "notes.txt", "mime_type": "text/plain"},
        )
        await _until(lambda: "Two lines." in fake.texts())

    asyncio.run(_run(fake, body))
    assert "not this file type" in fake.texts()[0]
    content = producer.payloads[0].messages[-1].content
    assert content[0].text == "<attachment name=notes.txt>\nline one\nline two\n</attachment>"


def _allow_code_tools(mode: str = "ask") -> None:
    studio_db.upsert_chat_settings({"codeToolsEnabled": True, "permissionMode": mode})
    tg.change_state(lambda state: state.update(allowTools = True))


@pytest.mark.parametrize("button, verdict", [("ok", "allow"), ("no", "deny")])
def test_a_tool_approval_round_trips_through_inline_buttons(monkeypatch, button, verdict):
    fake = FakeTelegram()
    producer = AsksFirst()
    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", producer)
    _pair_owner()
    _allow_code_tools()

    async def body(channel):
        fake.dm(OWNER_ID, "list my files")
        prompt = await _until(lambda: [p for p in fake.sent() if "reply_markup" in p])
        approval_id = prompt[0]["reply_markup"]["inline_keyboard"][0][0]["callback_data"][3:]
        assert "terminal" in prompt[0]["text"]
        fake.press(STRANGER_ID, f"ok:{approval_id}")
        await _until(lambda: fake.sent("answerCallbackQuery"))
        assert producer.verdicts == []
        fake.press(OWNER_ID, f"{button}:{approval_id}")
        await _until(lambda: f"The call was {verdict}." in fake.texts())

    asyncio.run(_run(fake, body))
    assert producer.verdicts == [verdict]
    assert producer.payload.permission_mode == "ask" and producer.payload.confirm_tool_calls is True
    assert producer.payload.enabled_tools == ["python", "terminal", "edit_file", "view_image"]
    edited = fake.sent("editMessageText")
    assert len(edited) == 1 and edited[0]["text"].endswith(
        "Allowed." if verdict == "allow" else "Denied."
    )


def test_an_unanswered_approval_is_denied(monkeypatch):
    fake = FakeTelegram()
    producer = AsksFirst()
    monkeypatch.setattr(inference_routes, "produce_openai_chat_completions", producer)
    monkeypatch.setattr(tg, "_APPROVAL_SECONDS", 0.2)
    _pair_owner()
    _allow_code_tools()

    async def body(channel):
        fake.dm(OWNER_ID, "list my files")
        await _until(lambda: "The call was deny." in fake.texts())

    asyncio.run(_run(fake, body))
    assert producer.verdicts == ["deny"]
    assert fake.sent("editMessageText")[0]["text"].endswith("No answer in time. Denied.")


def test_tool_calls_follow_the_server_tool_policy(monkeypatch):
    from state import tool_policy

    _allow_code_tools("auto")
    state = tg.load_state()
    assert tg.tool_fields(state, "chat-1")["enabled_tools"]
    monkeypatch.setattr(tool_policy, "_tunnel_blocks_tools", lambda: True)
    assert tg.tool_fields(state, "chat-1") == {"tool_choice": "none", "enabled_tools": []}


def test_a_conflict_shows_in_the_status_and_clears(monkeypatch):
    fake = FakeTelegram()
    fake.conflict = True
    _pair_owner()

    async def body(channel):
        await _until(lambda: channel.state == "conflict")
        assert "Conflict" in channel.status()["error"]
        fake.conflict = False
        await _until(lambda: channel.state == "running", timeout = 8.0)
        assert channel.status()["error"] is None

    asyncio.run(_run(fake, body))


def test_a_rejected_token_stops_polling():
    _pair_owner()

    async def handle(request):
        return httpx.Response(
            401, json = {"ok": False, "error_code": 401, "description": "Unauthorized"}
        )

    async def body():
        channel = tg.TelegramChannel(
            SimpleNamespace(state = SimpleNamespace()),
            lambda: httpx.AsyncClient(transport = httpx.MockTransport(handle)),
        )
        await channel.reload()
        await _until(lambda: channel.state == "unauthorized")
        await channel.stop()
        assert channel.state == "off"

    asyncio.run(body())


def test_a_new_token_replaces_the_poller_and_disabling_stops_it():
    fake = FakeTelegram()
    _pair_owner()

    async def body():
        channel = _channel(fake)
        await channel.reload()
        await _until(lambda: channel.state == "running")
        tg.save_token(OTHER_TOKEN)
        await channel.reload()
        switched = len(fake.calls)
        await _until(lambda: len(fake.calls) > switched + 2)
        assert {token for token, _m, _p in fake.calls[switched:]} == {OTHER_TOKEN}
        tg.change_state(lambda state: state.update(enabled = False))
        await channel.reload()
        assert channel.state == "off" and channel._tasks == []
        stopped = len(fake.calls)
        await asyncio.sleep(0.2)
        assert len(fake.calls) == stopped

    asyncio.run(body())


def test_routes_save_the_token_encrypted_and_never_return_or_log_it(caplog):
    caplog.set_level(logging.DEBUG)
    fake = FakeTelegram()
    app = FastAPI()
    app.include_router(router, prefix = "/api/telegram")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.state.telegram_channel = _channel(fake)

    with TestClient(app) as client:
        assert client.put("/api/telegram", json = {"token": "not-a-token"}).status_code == 400
        saved = client.put("/api/telegram", json = {"token": TOKEN, "timezone": "Europe/Berlin"})
        assert saved.status_code == 200
        assert saved.json()["configured"] is True and saved.json()["enabled"] is True
        for _ in range(100):
            status = client.get("/api/telegram").json()
            if status["state"] == "running":
                break
            time.sleep(0.05)
        assert status["username"] == "studio_test_bot"
        fake.dm(STRANGER_ID, "hi")
        for _ in range(100):
            status = client.get("/api/telegram").json()
            if status["pending"]:
                break
            time.sleep(0.05)
        code = status["pending"][0]["code"]
        assert (
            client.post(f"/api/telegram/pairings/{code}", json = {"approve": True}).status_code == 200
        )
        assert client.delete(f"/api/telegram/users/{STRANGER_ID}").json()["users"] == []
        assert client.delete(f"/api/telegram/users/{STRANGER_ID}").status_code == 404
        tg.change_state(lambda state: state["users"].update({STRANGER_ID: {"name": "x"}}))
        assert client.put("/api/telegram", json = {"enabled": False}).json()["state"] == "off"
        bodies = [status, client.delete("/api/telegram/token").json()]
        assert bodies[-1]["configured"] is False
        assert bodies[-1]["users"] == [] and bodies[-1]["pending"] == []

    assert tg.load_state()["timezone"] == "Europe/Berlin"
    assert all(TOKEN not in json.dumps(body) for body in bodies)
    assert TOKEN not in json.dumps(tg.load_state())
    assert TOKEN not in caplog.text
    assert TOKEN.encode() not in studio_db_path().read_bytes()


def test_the_httpx_request_log_hides_the_token(caplog):
    caplog.set_level(logging.INFO, logger = "httpx")
    fake = FakeTelegram()
    _pair_owner()

    async def body(channel):
        await _until(lambda: channel.state == "running")

    asyncio.run(_run(fake, body))
    record = logging.LogRecord(
        "httpx",
        logging.INFO,
        __file__,
        1,
        "HTTP Request: %s %s",
        ("POST", httpx.URL(f"https://api.telegram.org/bot{TOKEN}/getMe")),
        None,
    )
    assert all(handler.filter(record) for handler in [tg._HIDE_TOKEN])
    assert TOKEN not in record.getMessage() and "<redacted>" in record.getMessage()
    assert TOKEN not in caplog.text
