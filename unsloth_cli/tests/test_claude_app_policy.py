# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import plistlib
import stat
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from studio.backend.utils import claude_desktop_policy as policy
from unsloth_cli.tests.test_start_app import (  # noqa: F401
    CLAUDE_PROFILE,
    CLI_KEY,
    _start_desktop,
    claude_app,
    start,
    studio,
)


@pytest.mark.parametrize("setting", ["inferenceProvider", "newManagedKey", None])
def test_managed_desktop_refuses_before_recovery(claude_app, monkeypatch, setting):
    def read_keys():
        if setting is None:
            raise PermissionError("private policy contents")
        return {"disableAutoUpdates", setting}

    monkeypatch.setattr(policy, "_managed_keys", read_keys)
    monkeypatch.setattr(start, "_recover_claude_app", lambda: pytest.fail("ran recovery"))
    result = _start_desktop()
    assert result.exit_code == 1 and "managed" in result.output
    assert "private policy contents" not in result.output
    assert not claude_app["calls"] and not claude_app["opened"]
    assert not claude_app["library"].exists()


def test_mac_machine_update_policy_allows_local_provider(claude_app, monkeypatch, tmp_path):
    name = "com.anthropic.claudefordesktop.plist"
    user = tmp_path / "test-user"
    user.mkdir()
    (user / name).write_bytes(plistlib.dumps({"inferenceProvider": "gateway"}))
    assert policy._mac_keys(tmp_path, user.name) == {"inferenceProvider"}
    (tmp_path / name).write_bytes(plistlib.dumps({"disableAutoUpdates": True}))
    monkeypatch.setattr(policy, "_managed_keys", lambda: policy._mac_keys(tmp_path, user.name))
    assert _start_desktop().exit_code == 0


def test_windows_hive_precedence(monkeypatch):
    values = {"machine": [("ignored", b"", 3)], "user": [("inferenceProvider", "gateway", 1)]}
    registry = SimpleNamespace(
        HKEY_LOCAL_MACHINE = "machine",
        HKEY_CURRENT_USER = "user",
        KEY_READ = 1,
        KEY_WOW64_64KEY = 2,
        REG_SZ = 1,
        REG_EXPAND_SZ = 2,
        REG_DWORD = 4,
        OpenKey = lambda hive, *args: nullcontext(hive),
        QueryInfoKey = lambda key: (0, len(values[key]), 0),
        EnumValue = lambda key, i: values[key][i],
    )
    monkeypatch.setitem(sys.modules, "winreg", registry)
    assert policy._windows_keys() == {"inferenceProvider"}
    values["machine"].append(("disableAutoUpdates", 1, 4))
    assert policy._windows_keys() == {"disableAutoUpdates"}


def test_linux_managed_settings_require_trusted_file_and_directory():
    path = Mock()
    path.lstat.return_value = SimpleNamespace(st_mode = stat.S_IFREG | 0o644, st_uid = 0)
    path.parent.lstat.return_value = SimpleNamespace(st_mode = stat.S_IFDIR | 0o755, st_uid = 0)
    path.read_text.return_value = '{"inferenceProvider":"gateway"}'
    assert policy._linux_keys(path) == {"inferenceProvider"}
    path.parent.lstat.return_value.st_uid = 1000
    with pytest.raises(ValueError):
        policy._linux_keys(path)


@pytest.mark.parametrize("configured", [True, False])
def test_cached_remote_key_never_prompts_or_quits_desktop(claude_app, monkeypatch, configured):
    remote = "https://studio.example.com"
    if configured:
        monkeypatch.setenv("UNSLOTH_STUDIO_URL", remote)
        monkeypatch.setattr(start, "_recover_claude_app", lambda: pytest.fail("ran recovery"))
    monkeypatch.setattr(start, "find_studio_server", lambda: remote)
    start._remember_key(start._key_cache_path(), remote, CLI_KEY, "saved")
    claude_app["pids"].append(42)
    monkeypatch.setattr(start, "_confirm_claude_app_quit", lambda: pytest.fail("asked to quit"))
    result = _start_desktop()
    assert result.exit_code == 1 and "--api-key" in result.output
    assert CLI_KEY not in result.output
    assert not claude_app["quit"] and not claude_app["opened"] and not claude_app["minted"]


def test_explicit_remote_key_can_launch_desktop(claude_app, monkeypatch):
    remote = "https://studio.example.com"
    monkeypatch.setenv("UNSLOTH_STUDIO_URL", remote)
    monkeypatch.setattr(start, "find_studio_server", lambda: remote)
    path = claude_app["library"] / f"{CLAUDE_PROFILE}.json"
    seen = {}
    claude_app["while_running"] = lambda: seen.update(json.loads(path.read_text()))
    result = _start_desktop("--api-key", CLI_KEY)
    assert result.exit_code == 0, result.output
    assert seen["inferenceGatewayBaseUrl"].startswith("http://127.0.0.1:")
    assert seen["inferenceGatewayApiKey"].startswith("unsloth-claude-")
    assert CLI_KEY not in json.dumps(seen)
    assert not path.exists() and not claude_app["minted"] and CLI_KEY not in result.output
