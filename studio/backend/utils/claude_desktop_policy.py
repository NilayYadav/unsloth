# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Check whether Claude Desktop can use the local configuration library."""

import json
import os
from pathlib import Path
import sys


# A profile containing only these keys leaves the local provider editable.
# https://claude.com/docs/third-party/claude-desktop/mdm#update-keys-and-managed-precedence
_APP_BEHAVIOR_KEYS = {
    "disableAutoUpdates",
    "releaseChannel",
    "autoUpdaterEnforcementHours",
    "autoUpdaterIdleRestartHours",
    "installedUpdateEnforcementHours",
    "relaunchEnforcementHours",
    "configRecheckIntervalMinutes",
    "egressProxyUrl",
    "egressProxyPacUrl",
    "installedUpdateEnforcementEnabled",
    "updateViaUpdatesHost",
    "disableWslSessions",
    "claudeCodeProcessWrapperEnabled",
    "builtinBrowserClientCertificateHosts",
    "remoteFileDownloads",
    "organizationAnnouncement",
    "deploymentLogo",
    "disableConfigDeprecationWarnings",
    "sshHostProgramsPreinstalled",
}


def _windows_keys():
    import winreg

    # A machine policy shadows the entire user policy, including when a
    # REG_EXPAND_SZ value selects the hive without supplying a setting.
    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            handle = winreg.OpenKey(
                hive, r"SOFTWARE\Policies\Claude", 0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY
            )
        except FileNotFoundError:
            continue
        with handle as key:
            names = set()
            present = False
            for index in range(winreg.QueryInfoKey(key)[1]):
                name, _, kind = winreg.EnumValue(key, index)
                if kind in (winreg.REG_SZ, winreg.REG_DWORD):
                    names.add(name)
                    present = True
                elif kind == winreg.REG_EXPAND_SZ:
                    present = True
            if present:
                return names
    return set()


def _mac_keys(root: Path, user: str):
    import plistlib
    for folder in (root, root / user):
        try:
            with (folder / "com.anthropic.claudefordesktop.plist").open("rb") as handle:
                profile = plistlib.load(handle)
        except FileNotFoundError:
            continue
        if not isinstance(profile, dict):
            raise ValueError("Invalid managed preferences")
        if profile:
            return set(profile)
    return set()


def _linux_keys(path: Path):
    import stat

    try:
        info = path.lstat()
    except FileNotFoundError:
        return set()
    directory = path.parent.lstat()
    # Desktop disables local configuration even for an invalid managed file.
    if (
        not stat.S_ISREG(info.st_mode)
        or not stat.S_ISDIR(directory.st_mode)
        or any(item.st_uid != 0 or item.st_mode & 0o022 for item in (info, directory))
    ):
        raise ValueError("Invalid managed file or directory")
    profile = json.loads(path.read_text(encoding = "utf-8"))
    if not isinstance(profile, dict):
        raise ValueError("Invalid managed settings")
    return set(profile)


def _managed_keys():
    if os.name == "nt":
        return _windows_keys()
    if sys.platform == "darwin":
        import pwd
        return _mac_keys(Path("/Library/Managed Preferences"), pwd.getpwuid(os.getuid()).pw_name)
    return _linux_keys(Path("/etc/claude-desktop/managed-settings.json"))


def policy_error():
    """Never include managed settings or their values in a diagnostic."""
    try:
        keys = _managed_keys()
    except Exception:
        # File, plist and registry failures must not be mistaken for an unmanaged device.
        return "Couldn't verify Claude Desktop's managed settings. Check the device policy before connecting."
    if keys - _APP_BEHAVIOR_KEYS:
        return (
            "Claude Desktop has a managed configuration that can override the local Unsloth "
            "profile. Check with your administrator before connecting."
        )
    return None
