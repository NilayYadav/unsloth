# SPDX-License-Identifier: AGPL-3.0-only
"""Connectors with a sign-in, used from Code through the running Studio."""

import asyncio
from contextlib import asynccontextmanager
import json
import socket
from types import SimpleNamespace
from urllib.parse import parse_qs

import anyio
from fastapi import FastAPI
import httpx
import pytest
from starlette.responses import JSONResponse

from auth import storage as auth_storage
from core import coding_connectors
from core.coding_capabilities import connector_token, write_catalog
from core.inference import mcp_client
from routes import coding, coding_connections
from storage import mcp_servers_db
from utils.account_context import OWNER
from utils.paths import auth_db_path

TOKEN = "code-session"


@pytest.fixture(autouse = True)
def isolated_studio(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(auth_storage, "DB_PATH", auth_db_path())
    monkeypatch.setattr(auth_storage, "_credential_encryption_key_cache", None)
    monkeypatch.setattr(mcp_client, "_oauth_token_store", None)
    monkeypatch.setattr(coding_connections, "_current_login", lambda account: True)


@asynccontextmanager
async def serving(app):
    import uvicorn

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level = "warning"))
        task = asyncio.create_task(server.serve(sockets = [listener]))
        try:
            with anyio.fail_after(30):
                while not server.started:
                    if task.done():
                        await task
                    await asyncio.sleep(0.01)
            yield f"http://127.0.0.1:{listener.getsockname()[1]}"
        finally:
            server.should_exit = True
            await task


class SignInServer:
    """An MCP server behind OAuth. Each refresh token works once, and using it again ends the sign-in."""

    def __init__(self):
        from fastmcp import FastMCP

        self.current, self.refreshes, self.valid, self.revoked = "r0", 0, set(), False
        self.calls = []
        tools = FastMCP("notes")

        @tools.tool
        async def create_page(title: str) -> str:
            self.calls.append(title)
            return f"made {title}"

        @tools.tool(annotations = {"readOnlyHint": False})
        def get_draft() -> str:
            """Reads by its name, but makes a draft when there is none."""
            return "draft"

        @tools.tool
        def hidden() -> str:
            return "off in Studio"

        self.mcp = tools.http_app()
        self.origin = ""

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] != "http":
            return await self.mcp(scope, receive, send)
        if path.startswith("/.well-known/oauth-protected-resource"):
            body = {"resource": self.origin + "/mcp", "authorization_servers": [self.origin]}
            return await JSONResponse(body)(scope, receive, send)
        if path.startswith("/.well-known/"):
            body = {
                "issuer": self.origin,
                "authorization_endpoint": self.origin + "/authorize",
                "token_endpoint": self.origin + "/token",
                "response_types_supported": ["code"],
            }
            return await JSONResponse(body)(scope, receive, send)
        if path == "/token":
            form = parse_qs((await receive())["body"].decode())
            if self.revoked or form["refresh_token"][0] != self.current:
                self.revoked = True
                self.valid.clear()
                return await JSONResponse({"error": "invalid_grant"}, 400)(scope, receive, send)
            self.refreshes += 1
            self.current, access = f"r{self.refreshes}", f"a{self.refreshes}"
            self.valid.add(access)
            await asyncio.sleep(0.2)
            body = {
                "access_token": access,
                "refresh_token": self.current,
                "token_type": "Bearer",
                "expires_in": 3600,
            }
            return await JSONResponse(body)(scope, receive, send)
        sent = dict(scope["headers"]).get(b"authorization", b"").decode().removeprefix("Bearer ")
        if sent not in self.valid:
            return await JSONResponse({}, 401)(scope, receive, send)
        await self.mcp(scope, receive, send)


async def sign_in(url: str) -> None:
    from mcp.shared.auth import OAuthClientInformationFull, OAuthMetadata, OAuthToken

    origin = url.removesuffix("/mcp")
    auth = mcp_client._oauth(url)
    auth.context.oauth_metadata = OAuthMetadata(
        issuer = origin,
        authorization_endpoint = origin + "/authorize",
        token_endpoint = origin + "/token",
    )
    adapter = auth.token_storage_adapter
    await adapter.set_client_info(
        OAuthClientInformationFull(
            client_id = "client",
            redirect_uris = ["http://localhost:1/callback"],
            token_endpoint_auth_method = "none",
        )
    )
    await adapter.set_tokens(OAuthToken(access_token = "stale", refresh_token = "r0", expires_in = 1))


@asynccontextmanager
async def signed_in_studio():
    remote = SignInServer()
    studio = FastAPI()
    studio.include_router(coding_connections.router, prefix = "/api/coding/connections")
    studio.state.coding_runtime = SimpleNamespace(
        _connection_token = TOKEN,
        _connection_account = SimpleNamespace(is_signed_in_owner = True),
        _account = OWNER,
        process = SimpleNamespace(returncode = None),
        _failure = None,
        _closing = False,
    )
    async with serving(remote) as remote.origin, serving(studio) as origin:
        url = remote.origin + "/mcp"
        await sign_in(url)
        mcp_servers_db.create_server(
            "notes", "Notes", url, use_oauth = True, disabled_tools_json = '["hidden"]'
        )
        yield remote, origin


def bridge(tmp_path, origin):
    from fastmcp.client.transports import StdioTransport

    catalog = tmp_path / "catalog.json"
    write_catalog(catalog, None, (origin, TOKEN))
    return StdioTransport(
        **json.loads(catalog.read_bytes())["mcpServers"]["studio-notes-notes"], keep_alive = False
    )


@pytest.fixture(autouse = True)
def owner_account(monkeypatch):
    real = coding_connections.bind_account
    monkeypatch.setattr(coding_connections, "bind_account", lambda account: real(OWNER))


@pytest.mark.asyncio
async def test_chat_and_code_share_one_sign_in_through_a_refresh(tmp_path):
    from fastmcp import Client

    async with signed_in_studio() as (remote, origin):
        async with (
            Client(bridge(tmp_path, origin)) as one,
            Client(bridge(tmp_path, origin)) as two,
        ):
            code = [c.call_tool_mcp("create_page", {"title": t}) for c, t in ((one, "a"), (two, "b"))]
            chat = asyncio.to_thread(
                mcp_client.call_tool_sync,
                remote.origin + "/mcp",
                None,
                "create_page",
                {"title": "chat"},
                use_oauth = True,
            )
            first, second, said = await asyncio.gather(*code, chat)
            assert [first.is_error, second.is_error] == [False, False]
            assert first.content[0].text == "made a" and "made chat" in said
            assert sorted(remote.calls) == ["a", "b", "chat"]
            assert remote.refreshes == 1 and not remote.revoked


@pytest.mark.asyncio
async def test_code_keeps_studios_limits_and_says_when_to_sign_in_again(tmp_path):
    from fastmcp import Client

    async with signed_in_studio() as (remote, origin), Client(bridge(tmp_path, origin)) as client:
        assert [tool.name for tool in await client.list_tools()] == ["create_page", "get_draft"]
        assert (await client.call_tool_mcp("hidden", {})).is_error

        remote.valid.clear()
        remote.revoked = True
        ended = await client.call_tool_mcp("create_page", {"title": "x"})
        assert ended.is_error and "Sign in to Notes again" in ended.content[0].text

        mcp_servers_db.update_server("notes", {"is_enabled": False})
        off = await client.call_tool_mcp("create_page", {"title": "x"})
        assert off.is_error and "connection changed" in off.content[0].text
        assert remote.calls == []


@pytest.mark.asyncio
async def test_a_connectors_key_opens_that_connector_only(tmp_path):
    async with signed_in_studio() as (_, origin), httpx.AsyncClient(base_url = origin) as client:
        path = "/api/coding/connections/connectors/notes/tools"
        body = {"revision": mcp_servers_db.get_server("notes")["updated_at"]}
        for bearer in ("other", TOKEN, connector_token(TOKEN, "mail")):
            headers = {"Authorization": f"Bearer {bearer}"}
            assert (await client.post(path, json = body, headers = headers)).status_code == 403
        key = {"Authorization": f"Bearer {connector_token(TOKEN, 'notes')}"}
        models = "/api/coding/connections/lab/v1/chat/completions"
        assert (await client.post(models, json = {"model": "m"}, headers = key)).status_code == 403
        catalog = tmp_path / "catalog.json"
        write_catalog(catalog, None, (origin, TOKEN))
        assert TOKEN not in catalog.read_text()
        assert (await client.post(path, json = body, headers = key)).status_code == 200
        assert (await client.post(path, json = {"revision": "old"}, headers = key)).status_code == 409


def test_sign_in_connectors_need_a_studio_to_ask(tmp_path):
    mcp_servers_db.create_server("notes", "Notes", "https://example.org/mcp", use_oauth = True)
    path = tmp_path / "catalog.json"
    write_catalog(path)
    assert json.loads(path.read_bytes())["mcpServers"] == {}


@pytest.mark.parametrize(
    ("mode", "tool", "saved", "decision"),
    [
        ("ask", "search", None, "ask"),
        ("ask", "create_page", {"create_page": "allow"}, "run"),
        ("auto", "search", None, "run"),
        ("auto", "create_page", None, "ask"),
        ("auto", "search", {"*": "ask"}, "ask"),
        ("off", "create_page", None, "run"),
        ("full", "create_page", None, "run"),
    ],
)
def test_a_connector_call_asks_by_chats_rules(mode, tool, saved, decision):
    mcp_servers_db.create_server("notes", "Notes", "https://example.org/mcp", use_oauth = True)
    if saved:
        mcp_servers_db.update_server("notes", {"tool_permissions_json": json.dumps(saved)})
    answer = coding_connectors.decide(mode, "studio-notes-notes", tool, {"query": "plans"})
    assert answer["decision"] == decision
    assert answer["reason"] == "It uses Notes."


@pytest.mark.asyncio
async def test_a_tools_own_mark_counts_before_chat_ever_listed_it():
    async with signed_in_studio():
        assert mcp_client.get_cached_tools("notes") is None
        assert coding_connectors.decide("auto", "studio-notes", "get_draft", {})["decision"] == "run"
        answer = await coding_connectors.check("auto", "studio-notes", "get_draft", {})
        assert answer["decision"] == "ask"


@pytest.mark.asyncio
async def test_a_connector_that_cannot_be_listed_is_still_judged():
    mcp_servers_db.create_server("gone", "Gone", "http://127.0.0.1:9/mcp", use_oauth = True)
    for tool, decision in (("create_page", "ask"), ("search", "run")):
        answer = await coding_connectors.check("auto", "studio-gone", tool, {})
        assert answer["decision"] == decision


def test_a_projects_own_server_never_borrows_a_studio_choice():
    mcp_servers_db.create_server("notes", "Notes", "https://example.org/mcp")
    mcp_servers_db.update_server("notes", {"tool_permissions_json": '{"*": "allow"}'})
    assert coding_connectors.decide("ask", "studio-notes", "create_page", {})["decision"] == "run"
    answer = coding_connectors.decide("ask", "notes", "create_page", {})
    assert answer["decision"] == "ask" and answer["reason"] == "It uses notes."


@pytest.mark.asyncio
async def test_googles_confirmation_reaches_every_open_view(monkeypatch):
    monkeypatch.setattr(coding, "_open_views", set())
    assert coding.google_prompter() is None
    queues = [asyncio.Queue(), asyncio.Queue()]
    coding._open_views.update((str(i), queue) for i, queue in enumerate(queues))
    coding.google_prompter()({"google_approval": "id"})
    assert [queue.get_nowait() for queue in queues] == [{"google_approval": "id"}] * 2
