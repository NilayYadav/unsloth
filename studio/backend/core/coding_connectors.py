# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Let Code use Studio's connectors: when a call asks first, and the calls that need Studio's sign-in."""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any, Callable, Optional

from core.coding_capabilities import connector_id, shared_server
from core.inference import mcp_client
from storage import mcp_servers_db

logger = logging.getLogger(__name__)

CONNECT_TIMEOUT = 60.0
CALL_TIMEOUT = 300.0
LISTING_TIMEOUT = 15.0
GOOGLE_SESSION = "coding"
CHANGED = "This connection changed. Open a new Code conversation."
UNAVAILABLE = "This tool is unavailable."


class ConnectorError(Exception):
    pass


async def check(mode: str, server: str, tool: str, arguments: dict) -> dict:
    server_id = connector_id(server)
    row = await asyncio.to_thread(mcp_servers_db.get_server, server_id) if server_id else None
    if mode == "auto" and shared_server(row) and mcp_client.needs_discovery(server_id):
        await _learn_tools(row)
    return await asyncio.to_thread(decide, mode, server, tool, arguments)


async def _learn_tools(row: dict) -> None:
    """A tool's own read-only or destructive mark counts here as it does in Chat, which may not have listed it yet."""
    from core.inference import tools

    # As in a scheduled run, an ended sign-in never opens a browser.
    scheduled = tools._MCP_ALLOW_DISABLED.set(True)
    try:
        await asyncio.wait_for(tools._discover_and_keep(row, scheduled = True), LISTING_TIMEOUT)
    except Exception as exc:  # noqa: BLE001
        logger.info("Listing a connector's tools for Code failed: %s", type(exc).__name__)
    finally:
        tools._MCP_ALLOW_DISABLED.reset(scheduled)


def decide(mode: str, server: str, tool: str, arguments: dict) -> dict:
    """Judge one connector call by the rules Chat uses, saved per-tool choices included."""
    from core.inference.mcp_permissions import needs_approval
    from core.inference.tools import is_high_risk_tool_call

    server_id = connector_id(server)
    row = mcp_servers_db.get_server(server_id) if server_id else None
    # "own-" keeps a server from the project's own .mcp.json from matching one of Studio's.
    name = f"mcp__{server_id if row else 'own-' + server}__{tool}"
    asks = mode not in ("off", "full") and needs_approval(
        name,
        arguments,
        mode,
        lambda: is_high_risk_tool_call(name, arguments),
        for_agent = True,
    )
    return {
        "decision": "ask" if asks else "run",
        "reason": f"It uses {row['display_name'] if row else server}.",
        "sandbox": False,
    }


def _saved(server_id: str, revision: str) -> dict:
    row = mcp_servers_db.get_server(server_id)
    if not shared_server(row) or not row["use_oauth"] or row["updated_at"] != revision:
        raise ConnectorError(CHANGED)
    return row


def _usable(row: dict, tool) -> bool:
    return mcp_client.tool_enabled(row, tool.name) and mcp_client.tool_visible_to(
        tool.model_dump(by_alias = True), "model"
    )


def _wire(value) -> dict:
    return value.model_dump(mode = "json", by_alias = True, exclude_none = True)


async def _list_tools(client, row: dict, oauth: dict) -> list:
    from mcp.shared.exceptions import MCPError
    from mcp_types import METHOD_NOT_FOUND

    try:
        tools = await client.list_tools()
    except MCPError as exc:
        if exc.error.code != METHOD_NOT_FOUND:
            raise
        return []
    granted = await mcp_client._granted_tools(row["url"], oauth) if oauth.get("oauth_scopes") else None
    return [t for t in tools if _usable(row, t) and (granted is None or t.name in granted)]


async def request(
    server_id: str,
    revision: str,
    operation: str,
    *,
    name: str = "",
    arguments: Optional[dict] = None,
    show_google: Optional[Callable[[dict], Any]] = None,
) -> dict:
    row = await asyncio.to_thread(_saved, server_id, revision)
    url = row["url"]
    # An ended sign-in fails the call. It never opens a browser in the middle of one.
    oauth = {**mcp_client.oauth_client_kwargs(row), "oauth_flow": mcp_client.OAUTH_FLOW_WEB}
    stopped = threading.Event()

    def current() -> bool:
        try:
            return _saved(server_id, revision)["url"] == url
        except ConnectorError:
            return False

    async def run() -> dict:
        connection = mcp_client._client(url, mcp_client.connection_headers(row), True, **oauth)
        if operation == "call" and oauth.get("oauth_scopes"):
            from core.inference.mcp_connectors import google_approval_handler, google_connector

            entry = google_connector(url)
            if entry is not None:
                connection.set_elicitation_callback(
                    google_approval_handler(
                        entry, name, GOOGLE_SESSION, show_google, stopped, current
                    )
                )
        async with connection as client:
            if operation == "resources":
                return {"resources": await mcp_client.list_model_resources(client, url) or []}
            if operation == "read":
                listed = await mcp_client.list_model_resources(client, url) or []
                if not any(str(record["uri"]) == name for record in listed):
                    raise ConnectorError("This resource is unavailable.")
                return _wire(await client.read_resource_mcp(name))
            tools = await _list_tools(client, row, oauth)
            if operation == "tools":
                return {"tools": [_wire(tool) for tool in tools]}
            if not any(tool.name == name for tool in tools):
                raise ConnectorError(UNAVAILABLE)
            if not await asyncio.to_thread(current):
                raise ConnectorError(CHANGED)
            return _wire(await client.call_tool_mcp(name, arguments or {}))

    try:
        return await asyncio.wait_for(
            run(), CALL_TIMEOUT if operation in ("call", "read") else CONNECT_TIMEOUT
        )
    except ConnectorError:
        raise
    except TimeoutError as exc:
        raise ConnectorError(f"{row['display_name']} took too long to answer.") from exc
    except Exception as exc:
        if mcp_client.sign_in_required(exc) is not None:
            raise ConnectorError(
                f"Sign in to {row['display_name']} again in Settings, under Apps, MCP & Skills."
            ) from exc
        mcp_client._hide_address(exc, url)
        raise
    finally:
        stopped.set()
