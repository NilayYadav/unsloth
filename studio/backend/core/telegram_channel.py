# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Telegram bot that answers paired DMs with the loaded chat model; see studio/TELEGRAM.md."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import os
import re
import secrets
import threading
import time
import uuid
from functools import partial
from typing import Any, Callable, Optional

import httpx

from loggers import get_logger
from utils.account_context import OWNER, OWNER_USERNAME, arun_as, run_as

logger = get_logger(__name__)

# Dev and tests only: point the bot at a fake Bot API server.
API_BASE_ENV = "UNSLOTH_STUDIO_TELEGRAM_API_BASE"
TOKEN_KIND = "telegram_bot_token"
TOKEN_SCOPE = "default"
STATE_KEY = "telegram_channel"
TOKEN_PATTERN = re.compile(r"^\d{5,}:[A-Za-z0-9_-]{30,}$")
_TOKEN_IN_TEXT = re.compile(r"\d{5,}:[A-Za-z0-9_-]{30,}")
MESSAGE_LIMIT = 4096
_POLL_SECONDS = 25
_RETRY_MAX_SECONDS = 15.0
_CODE_TTL_MS = 60 * 60 * 1000
_MAX_PENDING = 3
# The first reply and one reminder; after that an unpaired sender gets silence.
_CODE_REPLIES = 2
_APPROVAL_SECONDS = 300.0
_TYPING_SECONDS = 4.0
_MAX_FILE_BYTES = 10 * 1024 * 1024
_TEXT_FILE_CHARS = 48_000
_QUEUE_SIZE = 20
_TEXT_TYPES = ("application/json", "application/xml", "application/x-yaml", "application/yaml")
_TEXT_SUFFIXES = (
    ".txt",
    ".md",
    ".csv",
    ".json",
    ".py",
    ".js",
    ".ts",
    ".yaml",
    ".yml",
    ".xml",
    ".log",
)

_FAILURES = {
    "no_model": "No model is loaded in Studio. Load a chat model in Studio, then send your message again.",
    "empty": "The model returned an empty reply.",
    "timeout": "The reply took too long and was stopped.",
    "time_limit": "The reply took too long and was stopped.",
    "cancelled": "Studio stopped before it finished answering.",
    "interrupted": "Studio stopped before it finished answering.",
}

_state_lock = threading.Lock()


def api_base() -> str:
    return (os.environ.get(API_BASE_ENV) or "https://api.telegram.org").rstrip("/")


def redact(text: str) -> str:
    return _TOKEN_IN_TEXT.sub("<redacted>", text)


class _HideToken(logging.Filter):
    """httpx logs every request URL, and a Bot API URL carries the token."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(
                redact(str(arg)) if isinstance(arg, (str, httpx.URL)) else arg
                for arg in record.args
            )
        return True


_HIDE_TOKEN = _HideToken()


class TelegramError(Exception):
    def __init__(self, code: int, description: str):
        super().__init__(description)
        self.code = code
        self.description = description


def _now_ms() -> int:
    return int(time.time() * 1000)


def get_token() -> Optional[str]:
    from storage.credential_secrets import get_secret
    return run_as(OWNER, get_secret, TOKEN_KIND, TOKEN_SCOPE)


def token_saved() -> bool:
    from storage.credential_secrets import secret_row_exists
    return run_as(OWNER, secret_row_exists, TOKEN_KIND, TOKEN_SCOPE)


def save_token(token: str) -> None:
    from storage.credential_secrets import upsert_secret
    run_as(OWNER, upsert_secret, TOKEN_KIND, TOKEN_SCOPE, token)


def delete_token() -> None:
    from storage.credential_secrets import delete_secret
    run_as(OWNER, delete_secret, TOKEN_KIND, TOKEN_SCOPE)


def load_state() -> dict:
    from storage.studio_db import get_app_setting

    state: dict = {
        "enabled": False,
        "allowTools": False,
        "timezone": "UTC",
        "subject": None,
        "users": {},
        "pending": {},
    }
    stored = run_as(OWNER, get_app_setting, STATE_KEY, None)
    if isinstance(stored, dict):
        state.update((key, value) for key, value in stored.items() if key in state)
    return state


def change_state(change: Callable[[dict], Any]) -> Any:
    from storage.studio_db import upsert_app_settings
    with _state_lock:
        state = load_state()
        result = change(state)
        run_as(OWNER, upsert_app_settings, {STATE_KEY: state}, read_back = False)
        return result


def display_name(user: dict) -> str:
    if user.get("username"):
        return f"@{user['username']}"
    name = " ".join(part for part in (user.get("first_name"), user.get("last_name")) if part)
    return name or str(user.get("id"))


def gate(state: dict, sender: dict, chat_id: Any, now_ms: int) -> tuple[str, Optional[str]]:
    """``deliver``, ``drop``, or ``pair`` with the code to send; mutates ``state["pending"]``."""
    user_id = str(sender["id"])
    if user_id in state["users"]:
        return "deliver", None
    pending = state["pending"]
    for code in [code for code, entry in pending.items() if entry["expiresAt"] <= now_ms]:
        del pending[code]
    for code, entry in pending.items():
        if entry["userId"] == user_id:
            if entry["replies"] >= _CODE_REPLIES:
                return "drop", None
            entry["replies"] += 1
            return "pair", code
    if len(pending) >= _MAX_PENDING:
        return "drop", None
    code = secrets.token_hex(3)
    pending[code] = {
        "userId": user_id,
        "chatId": str(chat_id),
        "name": display_name(sender),
        "createdAt": now_ms,
        "expiresAt": now_ms + _CODE_TTL_MS,
        "replies": 1,
    }
    return "pair", code


def split_text(text: str, limit: int = MESSAGE_LIMIT) -> list[str]:
    chunks: list[str] = []
    rest = text
    while len(rest) > limit:
        for separator in ("\n\n", "\n", " ", ""):
            cut = rest.rfind(separator, 0, limit) if separator else limit
            if cut >= limit // 2:
                break
        chunks.append(rest[:cut])
        rest = rest[cut + len(separator) :]
    if rest.strip() or not chunks:
        chunks.append(rest)
    return chunks


def _reads_images() -> bool:
    from routes.inference import _peek_inference_backend, get_llama_cpp_backend

    llama = get_llama_cpp_backend()
    if getattr(llama, "is_loaded", False):
        return bool(getattr(llama, "is_vision", False))
    backend = _peek_inference_backend()
    active = getattr(backend, "active_model_name", None)
    return bool(((getattr(backend, "models", None) or {}).get(active) or {}).get("is_vision"))


def tool_fields(state: dict, session_id: str) -> dict:
    """The user's Chat tools, when the owner lets Telegram run them and the server's tool policy does."""
    from core.scheduled_tasks.scheduler import _CODE_TOOLS
    from state.tool_policy import get_tool_policy
    from storage import studio_db

    none = {"tool_choice": "none", "enabled_tools": []}
    if not state["allowTools"] or get_tool_policy() is False:
        return none
    chat = run_as(OWNER, studio_db.list_chat_settings)
    code = chat.get("codeToolsEnabled") is True
    enabled = [
        *(["web_search"] if chat.get("toolsEnabled") is True else []),
        *(_CODE_TOOLS if code else ()),
    ]
    mcp = chat.get("mcpEnabledForChat") is True
    if not enabled and not mcp:
        return none
    mode = chat.get("permissionMode")
    if mode not in ("ask", "auto", "off"):
        legacy = chat.get("confirmToolCalls")
        mode = "auto" if legacy is None else ("ask" if legacy else "off")
    fields: dict = {
        "enable_tools": True,
        "enabled_tools": enabled,
        "mcp_enabled": mcp,
        "run_tools_locally": True,
        "permission_mode": mode,
        "sandbox_level": "low" if chat.get("sandboxLevel") == "low" else "high",
    }
    if mode == "ask":
        fields["confirm_tool_calls"] = True
    if isinstance(chat.get("maxToolCallsPerMessage"), int):
        fields["max_tool_calls_per_message"] = chat["maxToolCallsPerMessage"]
    if code:
        fields["session_id"] = session_id
    return fields


class TelegramChannel:
    def __init__(
        self,
        app: Any,
        client_factory: Optional[Callable[[], httpx.AsyncClient]] = None,
    ):
        self.app = app
        self._client_factory = client_factory or (
            lambda: httpx.AsyncClient(timeout = httpx.Timeout(15.0, read = _POLL_SECONDS + 15.0))
        )
        self._lock = asyncio.Lock()
        self._client: Optional[httpx.AsyncClient] = None
        self._token: Optional[str] = None
        self._tasks: list[asyncio.Task] = []
        self._queue: Optional[asyncio.Queue] = None
        self._cancel: Optional[threading.Event] = None
        self._approvals: dict[str, dict] = {}
        self._background: set[asyncio.Task] = set()
        self.state = "off"
        self.error: Optional[str] = None
        self.username: Optional[str] = None

    def status(self) -> dict:
        state = load_state()
        now = _now_ms()
        return {
            "configured": token_saved(),
            "enabled": state["enabled"],
            "allow_tools": state["allowTools"],
            "state": self.state,
            "username": self.username,
            "error": self.error,
            "users": [
                {"id": user_id, "name": entry.get("name"), "paired_at": entry.get("pairedAt")}
                for user_id, entry in state["users"].items()
            ],
            "pending": [
                {"code": code, "name": entry.get("name"), "expires_at": entry["expiresAt"]}
                for code, entry in state["pending"].items()
                if entry["expiresAt"] > now
            ],
        }

    async def reload(self) -> None:
        async with self._lock:
            await self._halt()
            state, token = await asyncio.to_thread(lambda: (load_state(), get_token()))
            if not (state["enabled"] and token):
                self.state, self.error = "off", None
                return
            httpx_logger = logging.getLogger("httpx")
            if _HIDE_TOKEN not in httpx_logger.filters:
                httpx_logger.addFilter(_HIDE_TOKEN)
            self._token, self.username = token, None
            self.state, self.error = "starting", None
            self._client = self._client_factory()
            self._queue = asyncio.Queue(maxsize = _QUEUE_SIZE)
            self._tasks = [
                asyncio.create_task(arun_as(OWNER, self._poll()), name = "telegram-poll"),
                asyncio.create_task(arun_as(OWNER, self._work()), name = "telegram-reply"),
            ]

    async def stop(self) -> None:
        async with self._lock:
            await self._halt()
            self.state, self.error = "off", None

    async def _halt(self) -> None:
        if self._cancel is not None:
            self._cancel.set()
        tasks, self._tasks = self._tasks, []
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout = 15.0)
        for entry in self._approvals.values():
            entry["timer"].cancel()
        self._approvals.clear()
        if self._client is not None:
            await self._client.aclose()
        self._client = self._token = self._queue = None

    async def call(self, method: str, **params: Any) -> Any:
        client, token = self._client, self._token
        if client is None or token is None:
            raise TelegramError(0, "Telegram is not running")
        response = await client.post(f"{api_base()}/bot{token}/{method}", json = params)
        try:
            data = response.json()
        except ValueError:
            raise TelegramError(response.status_code, f"HTTP {response.status_code}") from None
        if not data.get("ok"):
            code = int(data.get("error_code") or response.status_code)
            raise TelegramError(code, redact(str(data.get("description") or f"HTTP {code}")))
        return data.get("result")

    async def send(self, chat_id: Any, text: str, **params: Any) -> Optional[dict]:
        sent = None
        for chunk in split_text(text):
            sent = await self.call("sendMessage", chat_id = chat_id, text = chunk, **params)
        return sent

    async def _poll(self) -> None:
        offset: Optional[int] = None
        delay = 1.0
        while True:
            try:
                if self.username is None:
                    me = await self.call("getMe")
                    self.username = (me or {}).get("username")
                updates = await self.call(
                    "getUpdates",
                    timeout = _POLL_SECONDS,
                    allowed_updates = ["message", "callback_query"],
                    **({"offset": offset} if offset is not None else {}),
                )
                self.state, self.error = "running", None
                delay = 1.0
                for update in updates or ():
                    offset = int(update["update_id"]) + 1
                    try:
                        await self._handle(update)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.exception("telegram.update_failed")
                continue
            except asyncio.CancelledError:
                raise
            except TelegramError as exc:
                if exc.code in (401, 404):
                    self.state, self.error = "unauthorized", exc.description
                    return
                # 409: another getUpdates consumer or a webhook holds this token.
                self.state = "conflict" if exc.code == 409 else "error"
                self.error = exc.description
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                self.state, self.error = "error", redact(str(exc) or type(exc).__name__)
            await asyncio.sleep(delay)
            delay = min(delay * 2, _RETRY_MAX_SECONDS)

    async def _handle(self, update: dict) -> None:
        if isinstance(update.get("callback_query"), dict):
            await self._on_button(update["callback_query"])
            return
        message = update.get("message")
        if not isinstance(message, dict):
            return
        sender, chat = message.get("from") or {}, message.get("chat") or {}
        # DMs only: group messages are never read.
        if chat.get("type") != "private" or not sender.get("id") or sender.get("is_bot"):
            return
        user_id = str(sender["id"])
        if user_id not in (await asyncio.to_thread(load_state))["users"]:
            action, code = await asyncio.to_thread(
                change_state, lambda state: gate(state, sender, chat["id"], _now_ms())
            )
            if action == "pair":
                await self.send(
                    chat["id"],
                    f"Pairing code: {code}\n\nTo chat with Unsloth Studio, approve this code in "
                    "Studio under Settings > Remote & LAN > Telegram.",
                )
            return
        if (message.get("text") or "").strip() == "/start":
            await self.send(chat["id"], "Connected to Unsloth Studio. Send a message to chat.")
            return
        try:
            self._queue.put_nowait(message)
        except asyncio.QueueFull:
            await self.send(chat["id"], "Studio is busy. Send your message again in a moment.")

    async def _work(self) -> None:
        while True:
            message = await self._queue.get()
            chat_id = message["chat"]["id"]
            typing = asyncio.create_task(self._typing(chat_id))
            try:
                reply = await self._answer(message)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("telegram.reply_failed")
                reply = "Studio could not answer this message."
            finally:
                typing.cancel()
            if reply:
                with contextlib.suppress(TelegramError, httpx.HTTPError):
                    await self.send(chat_id, reply)

    async def _typing(self, chat_id: Any) -> None:
        while True:
            with contextlib.suppress(TelegramError, httpx.HTTPError):
                await self.call("sendChatAction", chat_id = chat_id, action = "typing")
            await asyncio.sleep(_TYPING_SECONDS)

    async def _attachment(self, message: dict) -> tuple[Optional[dict], Optional[str]]:
        photos, document = message.get("photo"), message.get("document")
        if not photos and not isinstance(document, dict):
            return None, None
        if photos:
            file, name, mime = photos[-1], "photo.jpg", "image/jpeg"
        else:
            file = document
            name = re.sub(r"[<>\r\n]", "_", str(document.get("file_name") or "file"))
            mime = str(document.get("mime_type") or "")
        image = mime.startswith("image/")
        text = (
            mime.startswith("text/") or mime in _TEXT_TYPES or name.lower().endswith(_TEXT_SUFFIXES)
        )
        if not image and not text:
            return None, "Studio can read photos and text files from Telegram, not this file type."
        if image and not await asyncio.to_thread(_reads_images):
            return (
                None,
                "The model loaded in Studio can't read images. Load a vision model, or send text.",
            )
        if int(file.get("file_size") or 0) > _MAX_FILE_BYTES:
            return None, "That file is too large. Studio reads files up to 10 MB from Telegram."
        info = await self.call("getFile", file_id = file["file_id"])
        data = await self._download(str((info or {}).get("file_path") or ""))
        if image:
            url = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
            return {
                "id": str(uuid.uuid4()),
                "type": "image",
                "name": name,
                "contentType": mime,
                "content": [{"type": "image", "image": url}],
            }, None
        from core.scheduled_tasks.scheduler import _ATTACHMENT_CUT_NOTE

        body = data.decode("utf-8", "replace")
        if len(body) > _TEXT_FILE_CHARS:
            body = body[:_TEXT_FILE_CHARS] + _ATTACHMENT_CUT_NOTE
        return {
            "id": str(uuid.uuid4()),
            "type": "document",
            "name": name,
            "contentType": mime or "text/plain",
            "content": [
                {"type": "text", "text": f"<attachment name={name}>\n{body}\n</attachment>"}
            ],
        }, None

    async def _download(self, file_path: str) -> bytes:
        client, token = self._client, self._token
        if client is None or token is None or not file_path:
            raise TelegramError(0, "Telegram did not return the file")
        data = bytearray()
        async with client.stream("GET", f"{api_base()}/file/bot{token}/{file_path}") as response:
            if response.status_code != 200:
                raise TelegramError(response.status_code, "The file download failed")
            async for chunk in response.aiter_bytes():
                data += chunk
                if len(data) > _MAX_FILE_BYTES:
                    raise TelegramError(413, "The file is too large")
        return bytes(data)

    async def _answer(self, message: dict) -> Optional[str]:
        from core.scheduled_tasks import scheduler

        sender = message["from"]
        user_id = str(sender["id"])
        text = str(message.get("text") or message.get("caption") or "").strip()
        attachment, problem = await self._attachment(message)
        if problem:
            return problem
        if not text and attachment is None:
            return "Studio reads text, photos and text files from Telegram."
        state = await asyncio.to_thread(load_state)
        entry = state["users"].get(user_id)
        if entry is None:
            return None
        thread_id = await asyncio.to_thread(_existing_thread, entry.get("threadId"))
        thread_id = thread_id or str(uuid.uuid4())
        now = _now_ms()
        task = {
            "id": f"telegram:{user_id}",
            "title": f"Telegram · {entry.get('name') or display_name(sender)}",
            "prompt": text or "(attachment)",
            "content": _model_content(text, attachment),
            "timezone": state["timezone"],
            "ownerSubject": state["subject"] or OWNER_USERNAME,
            "threadId": thread_id,
            "systemNote": _system_note(state["timezone"], now),
        }
        run = {"id": f"telegram-{uuid.uuid4().hex}", "source": "telegram"}
        tools = await asyncio.to_thread(tool_fields, state, thread_id)
        cancel = self._cancel = threading.Event()
        answer = failure = None
        try:
            answer = await scheduler.generate_answer(
                self.app,
                task,
                run,
                cancel,
                tools = tools,
                on_approval = partial(self._ask, message["chat"]["id"], user_id, run["id"]),
            )
        except scheduler.RunFailed as exc:
            failure = exc
        finally:
            self._cancel = None
            for approval_id, pending in list(self._approvals.items()):
                if pending["runId"] == run["id"]:
                    pending["timer"].cancel()
                    del self._approvals[approval_id]
        await asyncio.to_thread(
            _save_turn, user_id, task, run, text, attachment, answer, now, _now_ms()
        )
        if failure is not None:
            return _FAILURES.get(failure.code or "") or (
                f"Studio could not answer: {failure.message or failure.code or 'unknown error'}"
            )
        return answer.content

    def _ask(self, chat_id: Any, user_id: str, run_id: str, event: dict) -> None:
        task = asyncio.get_running_loop().create_task(
            self._send_approval(chat_id, user_id, run_id, event)
        )
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _send_approval(self, chat_id: Any, user_id: str, run_id: str, event: dict) -> None:
        approval_id = str(event.get("approval_id") or "")
        if not approval_id:
            return
        arguments = str(event.get("arguments_text") or event.get("arguments") or "")
        if len(arguments) > 800:
            arguments = arguments[:800] + "…"
        text = f"Studio wants to run {event.get('tool_name') or 'a tool'}:\n\n{arguments}"
        keyboard = {
            "inline_keyboard": [
                [
                    {"text": "Allow", "callback_data": f"ok:{approval_id}"},
                    {"text": "Deny", "callback_data": f"no:{approval_id}"},
                ]
            ]
        }
        try:
            sent = await self.call("sendMessage", chat_id = chat_id, text = text, reply_markup = keyboard)
        except (TelegramError, httpx.HTTPError):
            # Nobody can answer it, so do not leave the run waiting.
            await asyncio.to_thread(_resolve, approval_id, "deny")
            return
        self._approvals[approval_id] = {
            "chatId": chat_id,
            "userId": user_id,
            "runId": run_id,
            "messageId": sent["message_id"],
            "text": text,
            "timer": asyncio.create_task(self._expire(approval_id)),
        }

    async def _expire(self, approval_id: str) -> None:
        await asyncio.sleep(_APPROVAL_SECONDS)
        await self._decide(approval_id, "deny", "No answer in time. Denied.")

    async def _decide(self, approval_id: str, decision: str, label: str) -> bool:
        entry = self._approvals.pop(approval_id, None)
        if entry is None:
            return False
        if entry["timer"] is not asyncio.current_task():
            entry["timer"].cancel()
        await asyncio.to_thread(_resolve, approval_id, decision)
        with contextlib.suppress(TelegramError, httpx.HTTPError):
            await self.call(
                "editMessageText",
                chat_id = entry["chatId"],
                message_id = entry["messageId"],
                text = f"{entry['text']}\n\n{label}",
            )
        return True

    async def _on_button(self, query: dict) -> None:
        kind, _, approval_id = str(query.get("data") or "").partition(":")
        entry = self._approvals.get(approval_id)
        sender = str((query.get("from") or {}).get("id") or "")
        answered = False
        if kind in ("ok", "no") and entry is not None and entry["userId"] == sender:
            if sender in (await asyncio.to_thread(load_state))["users"]:
                allow = kind == "ok"
                answered = await self._decide(
                    approval_id, "allow" if allow else "deny", "Allowed." if allow else "Denied."
                )
        with contextlib.suppress(TelegramError, httpx.HTTPError):
            await self.call(
                "answerCallbackQuery",
                callback_query_id = query.get("id"),
                **({} if answered else {"text": "This request is no longer waiting."}),
            )

    async def approve(self, code: str, approve: bool) -> bool:
        def change(state: dict) -> Optional[dict]:
            entry = state["pending"].pop(code, None)
            if entry is None or entry["expiresAt"] <= _now_ms():
                return None
            if approve:
                state["users"][entry["userId"]] = {
                    "name": entry.get("name"),
                    "chatId": entry["chatId"],
                    "pairedAt": _now_ms(),
                }
            return entry

        entry = await asyncio.to_thread(change_state, change)
        if entry is not None and approve and self._client is not None:
            with contextlib.suppress(TelegramError, httpx.HTTPError):
                await self.send(
                    entry["chatId"], "Paired with Unsloth Studio. Send a message to chat."
                )
        return entry is not None


def _resolve(approval_id: str, decision: str) -> None:
    from state.tool_approvals import resolve_tool_decision
    run_as(OWNER, resolve_tool_decision, approval_id, decision)


def _model_content(text: str, attachment: Optional[dict]) -> Any:
    if attachment is None:
        return text
    parts: list[dict] = [{"type": "text", "text": text}] if text else []
    for part in attachment["content"]:
        if part["type"] == "image":
            parts.append({"type": "image_url", "image_url": {"url": part["image"]}})
        else:
            parts.append(part)
    return parts


def _system_note(zone: str, now_ms: int) -> str:
    from core.scheduled_tasks.scheduler import _local_time

    local = _local_time({"timezone": zone}, now_ms)
    when = f"{local:%A}, {local:%B} {local.day}, {local.year} at {local:%H:%M}"
    return (
        f"The user is chatting with you from Telegram on {when} ({zone}). Telegram shows your "
        "reply as plain text, so do not use Markdown formatting."
    )


def _existing_thread(thread_id: Optional[str]) -> Optional[str]:
    from storage import studio_db

    if not thread_id:
        return None
    thread = run_as(OWNER, studio_db.get_chat_thread, thread_id)
    return thread_id if thread is not None and not thread.get("pairId") else None


def _save_turn(
    user_id: str,
    task: dict,
    run: dict,
    text: str,
    attachment: Optional[dict],
    answer: Any,
    started_at: int,
    finished_at: int,
) -> None:
    run_as(
        OWNER,
        _save_turn_as_owner,
        user_id,
        task,
        run,
        text,
        attachment,
        answer,
        started_at,
        finished_at,
    )


def _save_turn_as_owner(
    user_id: str,
    task: dict,
    run: dict,
    text: str,
    attachment: Optional[dict],
    answer: Any,
    started_at: int,
    finished_at: int,
) -> None:
    from core.scheduled_tasks.scheduler import _answer_parts, _shown_branch
    from storage import studio_db

    thread_id = task["threadId"]
    answered_at = max(finished_at, started_at + 1)
    model = (answer.model or "") if answer is not None else ""
    checkpoint = ((answer.checkpoint or model) if answer is not None else "") or ""
    if studio_db.get_chat_thread(thread_id) is None:
        studio_db.upsert_chat_thread(
            {
                "id": thread_id,
                "title": task["title"],
                "modelType": "base",
                "modelId": checkpoint,
                "modelGgufVariant": answer.gguf_variant if answer is not None else None,
                "createdAt": started_at,
                "updatedAt": answered_at,
            }
        )

        def remember(state: dict) -> None:
            if user_id in state["users"]:
                state["users"][user_id]["threadId"] = thread_id

        change_state(remember)
        parent_id = None
    else:
        messages = studio_db.list_chat_messages(thread_id)
        if answer is not None and any(m["id"] == answer.chat_parent_id for m in messages):
            parent_id = answer.chat_parent_id
        else:
            branch = _shown_branch(messages)
            parent_id = branch[-1]["id"] if branch else None
    source = {"telegram": {"userId": user_id}}
    question_id = str(uuid.uuid4())
    rows = [
        {
            "id": question_id,
            "threadId": thread_id,
            "parentId": parent_id,
            "role": "user",
            "content": [{"type": "text", "text": text}] if text else [],
            **({"attachments": [attachment]} if attachment is not None else {}),
            "metadata": source,
            "createdAt": started_at,
        }
    ]
    if answer is not None:
        parts, metadata = _answer_parts(
            task, run, answer, checkpoint, model, started_at, answered_at, source = source
        )
        rows.append(
            {
                "id": str(uuid.uuid4()),
                "threadId": thread_id,
                "parentId": question_id,
                "role": "assistant",
                "content": parts,
                "metadata": metadata,
                "createdAt": answered_at,
            }
        )
    studio_db.sync_chat_messages(thread_id, rows, return_rows = False)
