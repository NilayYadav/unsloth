# SPDX-License-Identifier: AGPL-3.0-only
"""An embedding-host catalog for new Mimir conversations."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Literal

from core.inference import mcp_client, skills
from storage import mcp_servers_db
from utils.paths import studio_root


CodingLimit = Literal["local-command", "studio-internal", "unavailable"]


def mcp_coding_limit(row: dict) -> CodingLimit | None:
    if row.get("refused") or row.get("pending_setup"):
        return "unavailable"
    url = row["url"]
    if row.get("builtin_id"):
        return "studio-internal"
    if mcp_client.is_stdio(url):
        return "local-command"
    if mcp_client.is_studio_tools(url) or mcp_client.is_studio_decisions(url):
        return "studio-internal"
    return None


def shared_server(row: dict | None) -> bool:
    return bool(row and row["is_enabled"] and mcp_coding_limit(row) is None)


def connector_key(row: dict) -> str:
    plain = unicodedata.normalize("NFKD", row["display_name"]).encode("ascii", "ignore").decode()
    # The agent takes at most 64 letters, digits, "_" and "-".
    name = re.sub(r"[^a-z0-9]+", "-", plain.lower())[:32].strip("-")
    return "-".join(filter(None, ("studio", name, row["id"])))


def connector_id(key: str) -> str | None:
    return key.rpartition("-")[2] if key.startswith("studio-") else None


def connector_token(token: str, server_id: str) -> str:
    # Commands the agent runs can read the catalog, so the key in it opens this one connector only.
    return hmac.new(token.encode(), server_id.encode(), hashlib.sha256).hexdigest()


def write_catalog(
    path: Path,
    providers: dict | None = None,
    studio: tuple[str, str] | None = None,
) -> None:
    bridge = Path(__file__).resolve().parents[1] / "coding_mcp_bridge.py"
    servers = {
        connector_key(row): {
            "command": sys.executable,
            "args": ["-I", str(bridge), str(studio_root()), row["id"], row["updated_at"]],
            **(
                {
                    "env": {
                        "UNSLOTH_CODING_STUDIO_URL": studio[0],
                        "UNSLOTH_CODING_STUDIO_KEY": connector_token(studio[1], row["id"]),
                    }
                }
                if row["use_oauth"] and studio
                else {}
            ),
        }
        for row in mcp_servers_db.list_servers()
        if shared_server(row) and (studio or not row["use_oauth"])
    }
    content = json.dumps(
        {
            "mcpServers": servers,
            "agentSkillDirectories": [str(p) for p in skills.enabled_skill_directories()],
            **({"providers": providers} if providers is not None else {}),
        }
    ).encode()
    if path.is_file() and path.read_bytes() == content:
        return
    staged = tempfile.NamedTemporaryFile(dir = path.parent, delete = False)
    try:
        with staged:
            staged.write(content)
        os.replace(staged.name, path)
    finally:
        Path(staged.name).unlink(missing_ok = True)
