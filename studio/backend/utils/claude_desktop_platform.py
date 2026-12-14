# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Native Claude Desktop controls shared by Studio and the CLI. Keep this stdlib-only."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Optional


def profile_io(operation, *args, **kwargs):
    """Retry a Windows rename or deletion while a reader briefly holds the file.

    Windows can report access denied as well as a sharing or lock violation. Keep
    the existing file intact and propagate a persistent failure to the caller.
    """
    for delay in (0.025, 0.05, 0.1, 0.2, 0.4):
        try:
            return operation(*args, **kwargs)
        except OSError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33):
                raise
            time.sleep(delay)
    return operation(*args, **kwargs)


def windows_package() -> Optional[Path]:
    """MSIX apps launch through their registered identity, even with no readable exe."""
    result = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "(Get-AppxPackage -Name Claude).PackageFamilyName",
        ],
        capture_output = True,
        text = True,
        timeout = 15,
        check = True,
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    family = result.stdout.strip()
    if not family.startswith("Claude_") or not family[len("Claude_") :].isalnum():
        return None
    return Path("shell:AppsFolder") / f"{family}!Claude"


def windows_command(path: Optional[Path]) -> list:
    if path and path.name.lower() == "update.exe":
        return [str(path), "--processStart", "claude.exe"]
    if path and path.name.lower() == "claude.exe":
        return [str(path)]
    return [
        "powershell",
        "-NoProfile",
        "-Command",
        r'Start-Process "shell:AppsFolder\$((Get-AppxPackage -Name Claude).PackageFamilyName)!Claude"',
    ]


def desktop_pids() -> list:
    if os.name == "nt":
        # claude.exe is also Claude Code, so match the desktop app's install folders.
        command = [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-Process | Where-Object { $_.ProcessName -eq 'claude' -and "
            "$_.SessionId -eq (Get-Process -Id $PID).SessionId -and ($_.Path -like "
            "'*\\AnthropicClaude\\*' -or $_.Path -like '*\\WindowsApps\\Claude_*') } | "
            "ForEach-Object Id",
        ]
    else:
        name = "Claude" if sys.platform == "darwin" else "claude-desktop"
        command = ["pgrep", "-u", str(os.getuid()), "-x", name]
    try:
        result = subprocess.run(
            command,
            capture_output = True,
            text = True,
            timeout = 15,
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        raise OSError(
            "Couldn't check whether Claude Desktop is open. Check your installation and re-run."
        )
    if os.name != "nt" and result.returncode == 1:
        return []
    if result.returncode:
        raise OSError(
            "Couldn't check whether Claude Desktop is open. Check your installation and re-run."
        )
    return [int(pid) for pid in result.stdout.split() if pid.isdigit()]


def linux_main_pid(pids: list) -> Optional[int]:
    # The Electron helpers share the name, and a different installation can
    # be running. Never send a process-wide or name-wide kill.
    executable = shutil.which("claude-desktop")
    if executable:
        for pid in pids:
            with contextlib.suppress(OSError, ValueError):
                args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
                if not any(b"--type=" in arg for arg in args) and os.path.samefile(
                    os.fsdecode(args[0]), executable
                ):
                    return pid
    return None


def desktop_env(environ: dict) -> dict:
    """Leave room in Linux's 108-byte Unix socket path for Chromium's singleton socket."""
    env = dict(environ)
    if sys.platform == "linux" and len(os.fsencode(env.get("TMPDIR", ""))) > 70:
        env.pop("TMPDIR")
    return env


def wait_for_launch(launcher, processes) -> set:
    """A launcher can exit successfully before Desktop starts, or spawn a short-lived child."""
    deadline = time.monotonic() + 20
    seen = set()
    while time.monotonic() < deadline:
        if launcher is not None and launcher.poll() not in (None, 0):
            break
        pids = set(processes())
        if seen & pids:
            return seen & pids
        seen = pids
        time.sleep(0.5)
    raise OSError("Claude Desktop didn't start. Check that it opens normally and try again.")
