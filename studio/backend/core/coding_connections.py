# SPDX-License-Identifier: AGPL-3.0-only
"""Studio connections exposed to a signed-in account's Coding runtime."""

from __future__ import annotations

import asyncio
import json
from urllib.parse import quote, urlparse

from fastapi import HTTPException

from core.inference import usage_cap
from core.inference.external_provider import (
    _ANTHROPIC_THINKING_BUDGETS,
    _GEMINI3_FAMILY,
    _GEMINI3_PRO,
    _GEMINI_DUMMY_THOUGHT_SIGNATURE,
    _GEMINI_RESTRICTED_GENERATION,
    _OPENAI_REASONING_SUMMARY_UNSUPPORTED,
    _anthropic_model_newer_than_specs,
    _anthropic_text_is_sendable,
    _anthropic_thinking_spec,
    _is_openai_family_cloud,
    _sanitize_openai_reasoning_replay_item,
    keep_anthropic_blocks,
)
from core.inference.providers import (
    answers_decisions_only,
    external_model_accepts_images,
    get_connectable_provider_info,
    provider_default_models,
    speaks_native_gemini,
)
from hub.services.models import account_access
from routes.provider_credentials import provider_config_guard, resolve_provider_api_key_or_400
from storage import providers_db


CHAT_COMPLETIONS, MESSAGES, RESPONSES = "chat_completions", "anthropic_messages", "responses"
GEMINI = "google_generative_ai"
_OUTPUT_LIMITS = {
    CHAT_COMPLETIONS: ("max_completion_tokens", "max_tokens"),
    MESSAGES: ("max_tokens",),
    RESPONSES: ("max_output_tokens",),
    GEMINI: ("maxOutputTokens",),
}


def _api_format(row: dict | None) -> str | None:
    # Mimir runs tools on the Studio host, including on a resumed conversation.
    if not row or not row["is_enabled"] or providers_db.runs_tools_only_on_peer(row):
        return None
    kind = row["provider_type"]
    info = get_connectable_provider_info(kind)
    api_type = row.get("api_type") or "chat_completions"
    if (
        not info
        or kind == "openai_codex"
        or api_type != "chat_completions"
        or answers_decisions_only(kind, api_type)
        or not info.get("supports_streaming")
    ):
        return None
    if kind == "anthropic":
        return MESSAGES
    base_url = row["base_url"] or info["base_url"]
    if kind == "openai" and _is_openai_family_cloud(base_url):
        # Azure has not been tried with Code.
        return RESPONSES if urlparse(base_url).hostname == "api.openai.com" else None
    if kind == "gemini":
        return GEMINI if speaks_native_gemini(base_url) else CHAT_COMPLETIONS
    return CHAT_COMPLETIONS if info.get("openai_compatible", True) else None


def _selected_models(row: dict) -> list[str]:
    models = row["models"]
    if not models:
        from routes.providers import cached_catalog_models
        models = provider_default_models(row["provider_type"], cached_catalog_models())
    if row["provider_type"] == "gemini":
        # Picture models refuse tools.
        models = [m for m in models if "-image" not in m and "nano-banana" not in m]
    return models


async def refresh_codex_catalogs(*, force: bool) -> None:
    """A first sign-in needs plan evidence before a saved selection can cross accounts."""
    from core.inference import openai_codex_auth as auth, openai_codex_client as client

    rows = await asyncio.to_thread(providers_db.list_providers)
    for row in rows:
        if (
            row["provider_type"] != "openai_codex"
            or not row["is_enabled"]
            or not row.get("models")
            or row.get("shared_by_owner")
        ):
            continue
        provider_id = row["id"]
        bundle = await asyncio.to_thread(auth.load_oauth_bundle, provider_id)
        if not bundle or bundle.get("reauthorization_required"):
            continue
        if not force and bundle["account_id"] in (
            (bundle.get("plan_catalog") or {}).get("account_id"),
            bundle.get("catalog_account_id"),
        ):
            continue
        try:
            token, account_id = await auth.resolve_access(provider_id)
            await client.list_subscription_models(provider_id, token, account_id, force = force)
        except (auth.CodexAuthError, client.CodexTransportError):
            # The snapshot still serves other connections and this account's proven selection.
            continue


def _codex_selection(row: dict | None) -> tuple[str | None, list[dict]]:
    from core.inference import openai_codex_auth as auth
    from routes.providers import cached_catalog_model_context, cached_catalog_model_inputs

    if (
        not row
        or row["provider_type"] != "openai_codex"
        or not row["is_enabled"]
        or row.get("shared_by_owner")
        or row["base_url"] != auth.OPENAI_CODEX_API_BASE
    ):
        return None, []
    bundle = auth.load_oauth_bundle(row["id"])
    if not bundle or bundle.get("reauthorization_required"):
        return None, []
    account_id = bundle["account_id"]
    plan = bundle.get("plan_catalog")
    known = None
    if plan and plan["account_id"] == account_id:
        known = {entry["id"]: entry for entry in plan["models"]}
    elif bundle.get("catalog_account_id") != account_id:
        # A new sign-in can retain the previous subscription's selected slugs.
        return None, []

    models = []
    for model in dict.fromkeys(row["models"] or []):
        if known is not None and model not in known:
            continue
        entry = known.get(model, {}) if known is not None else {}
        vision = entry.get("vision")
        context = entry.get("context_length")
        models.append(
            {
                "id": model,
                "name": entry.get("display_name") or model,
                "supports_vision": vision
                if vision is not None
                else "image" in (cached_catalog_model_inputs("openai", model) or ()),
                "context_length": context
                if context and context > 0
                else cached_catalog_model_context("openai", model),
                "reasoning_efforts": entry.get("reasoning_efforts") or [],
                "supports_tools": True,
                "max_output_tokens": None,
            }
        )
    return account_id, models


def _claude_efforts(model: str) -> list[str]:
    spec = _anthropic_thinking_spec(model)
    if spec is None and not _anthropic_model_newer_than_specs(model):
        return []
    efforts = list(spec.efforts) if spec else ["low", "medium", "high", "xhigh", "max"]
    # Several models that think by default refuse to turn it off.
    if spec and spec.thinking_default_on:
        efforts.remove("none")
    if model.strip().lower().startswith(("claude-opus-4-6", "claude-sonnet-4-6")):
        efforts.remove("xhigh")
    return efforts


def _gemini_efforts(model: str) -> list[str]:
    name = model.strip().lower()
    if name.startswith("gemini-3-pro"):
        return ["low", "high"]
    if _GEMINI3_PRO.match(name) or name.startswith("gemini-pro-latest"):
        return ["low", "medium", "high"]
    if not _GEMINI3_FAMILY.match(name) and not name.startswith(
        ("gemini-flash-latest", "gemini-flash-lite-latest")
    ):
        return []
    levels = ["minimal", "low", "medium", "high"]
    if name.startswith("gemini-flash-latest") or _GEMINI_RESTRICTED_GENERATION.match(name):
        return levels[1:]
    return levels


def _chat_model(row: dict, info: dict, model: str) -> dict:
    from routes.providers import cached_catalog_model_entry

    api_format = _api_format(row)
    kind = row["provider_type"]
    # Local servers and gateways can reuse hosted slugs for a different deployment.
    default_url = info["base_url"].rstrip("/")
    hosted = (
        bool(default_url)
        and kind not in {"ollama", "lmstudio", "llama_cpp", "vllm", "custom"}
        and (row["base_url"] or default_url).rstrip("/") == default_url
    )
    namespace = "qwen" if kind == "qwencloud" else kind
    entry = cached_catalog_model_entry(namespace, model) if hosted else {}
    output = min(
        filter(None, (row.get("max_output_tokens"), entry.get("output_tokens"))), default = None
    )
    if isinstance(entry.get("input"), list) and model not in (info.get("model_capabilities") or {}):
        info = {**info, "model_capabilities": {model: {"vision": "image" in entry["input"]}}}
    vision = hosted and external_model_accepts_images(
        kind, info.get("supports_vision", False), model, info
    )
    efforts = None
    if api_format == MESSAGES:
        efforts = _claude_efforts(model)
    elif api_format == GEMINI:
        efforts = _gemini_efforts(model)
    elif api_format == RESPONSES:
        efforts = entry.get("efforts")
    return {
        "id": model,
        "name": model,
        "supports_vision": vision,
        **(
            {"supports_tools": True}
            if info.get("supports_tool_calling") and entry.get("tool_call") is True
            else {}
        ),
        **({"reasoning_efforts": efforts} if efforts else {}),
        "context_length": (row.get("context_windows") or {}).get(model) or entry.get("context"),
        "max_output_tokens": min(output, 2**32 - 1) if output else None,
    }


def provider_snapshot(origin: str, token: str) -> list[dict]:
    from utils.account_context import via_api_key_context

    if via_api_key_context():
        return []
    providers = []
    for row in providers_db.list_providers():
        kind = row["provider_type"]
        if kind == "openai_codex":
            api_format = RESPONSES
            _, models = _codex_selection(row)
        else:
            api_format = _api_format(row)
            info = get_connectable_provider_info(kind)
            if api_format is None or info is None:
                continue
            models = [
                _chat_model(row, info, model) for model in dict.fromkeys(_selected_models(row))
            ]
        if not models:
            continue
        providers.append(
            {
                "id": "studio-connection-" + row["id"],
                "name": row["display_name"],
                "base_url": f"{origin}/api/coding/connections/{quote(row['id'], safe = '')}/v1",
                "token": token,
                "models": models,
                **({"api_format": api_format} if api_format != CHAT_COMPLETIONS else {}),
            }
        )
    return providers


def _sendable_block(block: dict) -> bool:
    if block.get("type") == "thinking":
        # Other models leave no signature, or an OpenAI reasoning item as JSON.
        return bool(block.get("signature")) and not block["signature"].startswith("{")
    return block.get("type") != "text" or _anthropic_text_is_sendable(block.get("text"))


def _messages_body(payload: dict) -> dict:
    body = {
        **payload,
        "messages": keep_anthropic_blocks(payload.get("messages") or [], _sendable_block),
    }
    if (payload.get("thinking") or {}).get("type") != "adaptive":
        return body
    spec = _anthropic_thinking_spec(payload["model"])
    if spec is None or spec.kind == "adaptive":
        body["thinking"] = {"type": "adaptive", "display": "summarized"}
        return body
    effort = (body.pop("output_config", None) or {}).get("effort")
    budget = min(_ANTHROPIC_THINKING_BUDGETS.get(effort, 1024), (body.get("max_tokens") or 0) - 1)
    if budget < 1024:
        del body["thinking"]
    else:
        body["thinking"] = {"type": "enabled", "budget_tokens": budget}
    return body


def _gemini_body(payload: dict) -> dict:
    contents = []
    for content in payload.get("contents") or []:
        parts = [dict(part) for part in content.get("parts") or []]
        calls = [part for part in parts if "functionCall" in part]
        # Another model's calls carry no signature, and Gemini 3 refuses them.
        if calls and not any("thoughtSignature" in part for part in calls):
            calls[0]["thoughtSignature"] = _GEMINI_DUMMY_THOUGHT_SIGNATURE
        contents.append({**content, "parts": parts})
    return {**{k: v for k, v in payload.items() if k != "model"}, "contents": contents}


def _responses_body(payload: dict) -> dict:
    items = []
    for item in payload.get("input") or []:
        if item.get("type") == "reasoning":
            item = _sanitize_openai_reasoning_replay_item(item)
            if not item or not item.get("encrypted_content"):
                continue
        else:
            # An ID makes OpenAI look for the reasoning it was saved with, which may be gone.
            item = {key: value for key, value in item.items() if key not in ("id", "status")}
        items.append(item)
    body = {**payload, "input": items}
    if "reasoning" in body and _OPENAI_REASONING_SUMMARY_UNSUPPORTED.match(
        payload["model"].strip().lower()
    ):
        body["reasoning"] = {"effort": body["reasoning"]["effort"]}
    return body


async def connection_request(
    connection_id: str,
    payload: dict,
    api_format: str = CHAT_COMPLETIONS,
):
    from core.inference.external_provider import ExternalProviderClient

    model = payload["model"]
    initial = await asyncio.to_thread(providers_db.get_provider, connection_id)
    shared = bool(initial and initial.get("shared_by_owner"))

    def resolve():
        row = providers_db.get_provider(connection_id)
        if (
            not row
            or shared != bool(row.get("shared_by_owner"))
            or _api_format(row) != api_format
            or model not in _selected_models(row)
        ):
            raise HTTPException(404, "This model is no longer available from this connection.")
        account_access.require_connection_model_allowed(row, model)
        api_key = resolve_provider_api_key_or_400(connection_id, None)
        info = get_connectable_provider_info(row["provider_type"])
        if info is None:
            raise HTTPException(404, "Connection provider not found.")
        try:
            client = ExternalProviderClient(
                provider_type = row["provider_type"],
                base_url = row["base_url"] or info["base_url"],
                request_usage = row.get("request_usage", False),
                first_token_timeout_minutes = row.get("first_token_timeout_minutes"),
                api_key = api_key,
                extra_headers = row.get("extra_headers"),
            )
        except ValueError:
            raise HTTPException(
                400, "This connection has an invalid provider configuration."
            ) from None
        client.set_header_context(None, model)
        cap = _chat_model(row, info, model)["max_output_tokens"]
        body = payload
        options = (payload.get("generationConfig") or {}) if api_format == GEMINI else payload
        limits = _OUTPUT_LIMITS[api_format]
        field = next((name for name in limits if name in options), limits[-1])
        if cap and (row.get("max_output_tokens") or field in options):
            requested = options.get(field)
            if requested is not None and (type(requested) is not int or requested <= 0):
                raise HTTPException(400, "The output token limit must be a positive integer.")
            body = {**options, field: min(requested or cap, cap)}
            if api_format == GEMINI:
                body = {**payload, "generationConfig": body}
        return client, body

    async with provider_config_guard(connection_id, shared_by_owner = shared):
        client, body = await asyncio.to_thread(resolve)
    if api_format == MESSAGES:
        body = _messages_body(body)
        exchange, call = client.open_messages(body), _MessagesCall
    elif api_format == GEMINI:
        body = _gemini_body(body)
        exchange, call = client.open_generate_content(model, body), _GeminiCall
    elif api_format == RESPONSES:
        body = _responses_body(body)
        exchange, call = client.open_responses(body), _ResponsesCall
    else:
        exchange, call = client.open_chat_completions(body), usage_cap.ModelCall
    if not usage_cap.enabled():
        return exchange, None
    messages = {RESPONSES: "input", GEMINI: "contents"}.get(api_format)
    prompt = {**body, "messages": body[messages]} if messages else body
    return exchange, call(client.token_source(), prompt)


class _MessagesCall(usage_cap.ModelCall):
    def __init__(self, source: str, payload: dict):
        super().__init__(source, payload)
        self._usage = {}

    def read(self, event):
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        if kind in ("message_start", "message_delta"):
            # The closing event may repeat only the counts that changed.
            holder = event.get("message") if kind == "message_start" else event
            self._usage |= {k: v for k, v in (holder.get("usage") or {}).items() if v is not None}
            super().read({"usage": self._usage})
        elif kind == "error":
            super().read({"error": True})
        elif kind == "content_block_delta":
            delta = event.get("delta") or {}
            self.hear(delta.get("text") or delta.get("thinking") or delta.get("partial_json"))


class _GeminiCall(usage_cap.ModelCall):
    def read(self, event):
        if not isinstance(event, dict):
            return
        usage = event.get("usageMetadata") or {}
        super().read(
            {
                "error": event.get("error"),
                "usage": {
                    "prompt_tokens": usage.get("promptTokenCount"),
                    "completion_tokens": (usage.get("candidatesTokenCount") or 0)
                    + (usage.get("thoughtsTokenCount") or 0),
                    "total_tokens": usage.get("totalTokenCount"),
                },
            }
        )
        for candidate in event.get("candidates") or []:
            for part in (candidate.get("content") or {}).get("parts") or []:
                call = part.get("functionCall")
                self.hear(part.get("text") or (json.dumps(call) if call else None))


class _ResponsesCall(usage_cap.ModelCall):
    """Feed native Responses events into the same ledger as Chat Completions."""

    def read(self, event):
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        if kind in ("response.completed", "response.incomplete"):
            super().read(event.get("response"))
        elif kind in ("response.failed", "error"):
            super().read({"error": True})
        elif kind in (
            "response.output_text.delta",
            "response.refusal.delta",
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
            "response.function_call_arguments.delta",
        ):
            self.hear(event.get("delta"))


async def responses_connection_request(connection_id: str, payload: dict):
    row = await asyncio.to_thread(providers_db.get_provider, connection_id)
    if row and row["provider_type"] == "openai":
        return await connection_request(connection_id, payload, RESPONSES)
    return await codex_connection_request(connection_id, payload)


async def codex_connection_request(connection_id: str, payload: dict):
    from core.inference.openai_codex_client import open_coding_responses

    def authorize():
        account, models = _codex_selection(providers_db.get_own_provider(connection_id))
        if not account or not any(model["id"] == payload["model"] for model in models):
            raise HTTPException(404, "This model is no longer available from this connection.")
        return account

    async with provider_config_guard(connection_id, shared_by_owner = False):
        account = await asyncio.to_thread(authorize)
    meter = None
    if usage_cap.enabled():
        meter = _ResponsesCall(
            usage_cap.CLOUD, {"messages": payload.get("input"), "tools": payload.get("tools")}
        )
    return open_coding_responses(connection_id, payload, account_id = account), meter
