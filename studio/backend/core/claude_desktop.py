# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Claude Desktop switched to Studio from the app's Settings → Agents, owned by this backend.

Studio owns the gateway until disconnect or shutdown. Both entry points lock
the same Claude profile directory, even with separate Studio homes. Each is
responsible for restoring the settings it changed after a crash.
"""

from __future__ import annotations

from contextlib import ExitStack
import json
import os
import sys
import threading
from pathlib import Path
from typing import Callable, NamedTuple, Optional

from loggers import get_logger
from utils import claude_desktop as cd
from utils.claude_desktop_policy import policy_error

logger = get_logger(__name__)

# Studio's desktop shell gives the backend ~5 s after SIGTERM before SIGKILL; leave room for the rest
# of shutdown. Whatever doesn't finish is switched back on the next start.
SHUTDOWN_QUIT_TIMEOUT = 2.5
QUIT_TIMEOUT = 30.0


class ClaudeDesktopError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class _Live(NamedTuple):
    gateway: cd.Gateway
    state: dict
    locks: ExitStack


_lock = threading.RLock()
_live: Optional[_Live] = None


def agents_root() -> Path:
    # Same directory as the CLI's `_agents_config_root()` (STUDIO_HOME/auth/agents).
    from utils.paths.storage_roots import studio_root
    return studio_root() / "auth" / "agents"


def _state_path() -> Path:
    return cd.state_path(agents_root())


MAPPINGS_NAME = "claude-desktop-models.json"


def _mappings_path() -> Path:
    return agents_root() / "app" / MAPPINGS_NAME


def saved_mappings() -> dict:
    """The slot → model choice from the card, kept across sessions (not secret). Defaults to the
    first slot following whatever Studio has loaded."""
    try:
        data = json.loads(_mappings_path().read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        data = None
    mappings = cd.normalize_mappings(
        (data or {}).get("mappings") if isinstance(data, dict) else None
    )
    return mappings or dict(cd.DEFAULT_MAPPINGS)


def save_mappings(mappings: dict) -> dict:
    normalized = cd.normalize_mappings(mappings)
    if not normalized:
        raise ClaudeDesktopError(400, "no_mapping", "Choose a model for at least one Claude model.")
    path = _mappings_path()
    path.parent.mkdir(parents = True, exist_ok = True, mode = 0o700)
    cd.write_file(path, json.dumps({"mappings": normalized}, indent = 2) + "\n")
    return normalized


def loaded_models() -> list:
    from routes.inference import _openai_model_objects
    return [
        entry
        for entry in _openai_model_objects() or ()
        if isinstance(entry, dict)
        and entry.get("id")
        and entry.get("task") is None
        and not entry.get("connection")
        and entry.get("loaded") is not False
    ]


def is_loaded(model_id: str) -> bool:
    try:
        return cd.loaded_matches(model_id, loaded_models())
    except Exception:
        return False


def loaded_model() -> Optional[cd.GatewayModel]:
    """The model Claude Desktop is routed to: whatever Studio has loaded right now."""
    models = loaded_models()
    return cd.gateway_model(models[0]) if models else None


def revoke_key(state: dict) -> bool:
    """Revoke the key a switch minted, whether Studio or the CLI made it."""
    from auth import storage

    key, key_id = state.get("key"), state.get("key_id")
    if key_id is None:
        return True
    try:
        username = state.get("username") or (
            storage.validate_api_key(key) if isinstance(key, str) else None
        )
        if username is None:
            return True  # already revoked or expired
        return bool(storage.revoke_api_key(username, int(key_id)))
    except Exception as exc:
        logger.warning("Couldn't revoke the Claude Desktop key %s: %s", key_id, exc)
        return False


def mint_key(username: str) -> tuple:
    from auth import storage
    key, row = storage.create_api_key(username = username, name = cd.KEY_NAME)
    return key, int(row["id"])


def _owner_kind(state: Optional[dict]) -> Optional[str]:
    if state is None:
        return None
    return (state.get("owner") or {}).get("kind") or "cli"


def status(model_provider: Optional[Callable] = None) -> dict:
    model_provider = model_provider or loaded_model
    with _lock:
        state = cd.read_state(_state_path())
        live = _live
    supported = cd.can_launch()
    app = cd.app_path() if supported else None
    owner = (state or {}).get("owner") or {}
    held_elsewhere = state is not None and live is None and cd.owner_alive(owner)
    try:
        current = model_provider()
        model = current.model_id if current is not None else None
    except Exception:
        model = None
    return {
        "supported": supported,
        "installed": app is not None,
        "app_path": str(app) if app is not None else None,
        "download_url": "" if sys.platform == "linux" else cd.DOWNLOAD_URL,
        "connected": live is not None,
        "held_by": _owner_kind(state) if held_elsewhere else None,
        "held_by_pid": owner.get("pid") if held_elsewhere else None,
        "running": cd.is_running() if supported else False,
        "model": model,
        "mappings": saved_mappings(),
        "routes": cd.route_names(),
    }


def _quit_hint() -> str:
    if sys.platform == "win32":
        return "Claude Desktop did not quit. Right-click Claude in the system tray and choose Quit, then try again."
    return "Claude Desktop did not quit. Quit it completely, then try again."


def _open(app: Path) -> None:
    try:
        cd.open_app(app)
    except OSError as exc:
        raise ClaudeDesktopError(
            409,
            "launch_failed",
            "Claude Desktop failed to start. Check that you can open it manually.",
        ) from exc


def _switch_back(state: dict, quit_timeout: float, revoke: Callable) -> list:
    try:
        notes = cd.switch_back(state, quit_timeout = quit_timeout)
    except cd.DesktopStillOpen as exc:
        raise ClaudeDesktopError(409, "quit_failed", _quit_hint()) from exc
    if not revoke(state):
        notes.append(f"Couldn't revoke the '{cd.KEY_NAME}' key; delete it in Settings → API.")
    _state_path().unlink(missing_ok = True)
    return notes


def _lock_profile(stack: ExitStack, targets: cd.Targets) -> None:
    """Match the CLI's nonblocking .unsloth.lock before reading or changing ownership.

    Keep the file in place. Unlinking it would let another process lock a different inode.
    """
    root = targets.third_party[0].meta.parent.parent
    path = root / ".unsloth.lock"
    try:
        root.mkdir(parents = True, exist_ok = True, mode = 0o700)
        if path.is_symlink():
            raise ClaudeDesktopError(409, "bad_config", "The Claude Desktop lock is a symlink.")
        fd = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
        stack.callback(os.close, fd)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            except PermissionError as exc:
                raise BlockingIOError from exc
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise ClaudeDesktopError(
            409, "in_use", "Another session is using Claude Desktop. Stop it before connecting."
        ) from exc
    except OSError as exc:
        raise ClaudeDesktopError(
            409, "bad_config", "Could not lock Claude Desktop settings."
        ) from exc

    journal = root / ".unsloth.json"
    if journal.exists() or journal.is_symlink():
        raise ClaudeDesktopError(
            409,
            "cli_recovery",
            "Run `unsloth start claude --app` to restore the interrupted terminal session first.",
        )


def _recover_locked(revoke: Callable, quit_timeout: float) -> list:
    path = _state_path()
    if path.is_symlink():
        raise ClaudeDesktopError(
            409, "bad_config", "The Claude Desktop recovery file is a symlink."
        )
    state = cd.read_state(path)
    if not state or cd.owner_alive(state.get("owner")) or state.get("cli_journal"):
        return []
    return _switch_back(state, quit_timeout, revoke)


def recover(revoke: Optional[Callable] = None, quit_timeout: float = 10.0) -> list:
    """Restore a crashed Studio session without touching an active or interrupted CLI session."""
    with _lock, ExitStack() as stack:
        if _live is not None or not cd.can_launch():
            return []
        state = cd.read_state(_state_path())
        if not state or state.get("cli_journal") or cd.owner_alive(state.get("owner")):
            return []
        try:
            _lock_profile(stack, cd.target_paths())
        except ClaudeDesktopError as exc:
            if exc.code in ("in_use", "cli_recovery"):
                return []
            raise
        # Ownership may have changed between the optimistic read and acquiring the lock.
        notes = _recover_locked(revoke or revoke_key, quit_timeout)
    for note in notes:
        logger.info("Claude Desktop: %s", note)
    return notes


def connect(
    upstream: str,
    username: str,
    restart: Optional[bool],
    *,
    model_provider: Optional[Callable] = None,
    mint: Optional[Callable] = None,
    revoke: Optional[Callable] = None,
) -> dict:
    """Point Claude Desktop at a gateway this backend runs.

    ``restart`` is the answer to "Claude is open — restart it?": None asks (``needs_restart``,
    nothing changed), True quits and reopens it, False switches the files and leaves the open
    app alone until the user restarts it (``pending_restart``)."""
    global _live
    model_provider = model_provider or loaded_model
    mint = mint or mint_key
    revoke = revoke or revoke_key
    with _lock, ExitStack() as stack:
        if _live is not None:
            return {"status": "connected"}
        if not cd.can_launch():
            raise ClaudeDesktopError(
                409, "not_supported", "Open Studio in a Windows, Linux or macOS desktop session."
            )
        app = cd.app_path()
        if app is None:
            raise ClaudeDesktopError(
                409,
                "not_installed",
                "Make sure claude-desktop is on your PATH."
                if sys.platform == "linux"
                else f"Install Claude Desktop from {cd.DOWNLOAD_URL}.",
            )
        policy = policy_error()
        if policy:
            raise ClaudeDesktopError(409, "managed", policy)
        targets = cd.target_paths()
        _lock_profile(stack, targets)
        _recover_locked(revoke, 10.0)
        path = _state_path()
        held = cd.read_state(path)
        if held is None and path.exists():
            raise ClaudeDesktopError(
                409, "bad_config", "Check the Claude Desktop recovery file before connecting."
            )
        if held and held.get("cli_journal") and not cd.owner_alive(held.get("owner")):
            raise ClaudeDesktopError(
                409,
                "cli_recovery",
                "Run `unsloth start claude --app` to finish terminal recovery first.",
            )
        if held is not None:
            raise ClaudeDesktopError(
                409,
                "in_use",
                "Claude Desktop is already on Unsloth for `unsloth start claude --app` "
                f"(PID {(held.get('owner') or {}).get('pid')}). Stop that one first.",
            )
        try:
            cd.snapshot(targets)
        except ValueError as exc:
            raise ClaudeDesktopError(
                409, "bad_config", f"{exc} Fix it and try again; nothing was changed."
            ) from exc
        running = cd.is_running()
        if running and restart is None:
            return {"status": "needs_restart"}

        gateway = state = None
        key_id = None
        try:
            key, key_id = mint(username)
            token = cd.new_token()
            gateway = cd.Gateway(
                upstream,
                key,
                model_provider,
                token,
                mappings = saved_mappings,
                is_loaded = is_loaded,
                ensure_loaded = lambda model_id: cd.load_model(upstream, key, model_id),
            ).start()
            state = cd.begin(
                path,
                targets,
                {
                    "base": upstream,
                    "username": username,
                    "key_id": key_id,
                    "gateway": gateway.base_url,
                },
                cd.owner_record("studio"),
            )
            if running and restart:
                cd.quit_app()
                if not cd.wait_for_exit(timeout = QUIT_TIMEOUT):
                    raise ClaudeDesktopError(
                        409,
                        "quit_failed",
                        _quit_hint(),
                    )
            try:
                # Claude writes its settings while it shuts down, so switch only once it is gone.
                cd.switch(path, state, targets, token)
            except ValueError as exc:
                raise ClaudeDesktopError(409, "bad_config", str(exc)) from exc
            if not running or restart:
                _open(app)
        except BaseException:
            if state is not None:
                cd.abort(path, state)
            if gateway is not None:
                gateway.stop()
            if key_id is not None:
                revoke({"key": key, "key_id": key_id})
            raise
        _live = _Live(gateway, state, stack.pop_all())
        logger.info("Claude Desktop switched to Unsloth (gateway %s).", gateway.base_url)
        return {"status": "pending_restart" if running and not restart else "connected"}


def set_mappings(mappings: dict, restart: Optional[bool]) -> dict:
    """Save the slot → model choice. Requests follow it at once; Claude reads the model names it
    shows only at startup, so an open, connected Claude is restarted (``restart`` True), left for
    its next launch (False) or asked about first (None → ``needs_restart``, nothing saved)."""
    normalized = cd.normalize_mappings(mappings)
    if not normalized:
        raise ClaudeDesktopError(400, "no_mapping", "Choose a model for at least one Claude model.")
    with _lock:
        live = _live
        running = live is not None and cd.is_running()
        if running and restart is None and normalized != saved_mappings():
            return {"status": "needs_restart"}
        save_mappings(normalized)
        if live is None:
            return {"status": "saved"}
        if not running:
            # "Start Claude" on the card, as in Ollama's settings: open it on the new mapping.
            if restart:
                app = cd.app_path()
                if app is not None:
                    _open(app)
            return {"status": "connected"}
        if not restart:
            return {"status": "pending_restart"}
        cd.quit_app()
        if not cd.wait_for_exit(timeout = QUIT_TIMEOUT):
            raise ClaudeDesktopError(409, "quit_failed", _quit_hint())
        app = cd.app_path()
        if app is not None:
            _open(app)
        return {"status": "connected"}


def disconnect(revoke: Optional[Callable] = None, quit_timeout: float = QUIT_TIMEOUT) -> list:
    """Quit Claude Desktop, put its own profile back and stop the gateway."""
    revoke = revoke or revoke_key
    with _lock:
        live = _live
        if live is None:
            state = cd.read_state(_state_path())
            if state is not None and cd.owner_alive(state.get("owner")):
                raise ClaudeDesktopError(
                    409,
                    "in_use",
                    "Claude Desktop is on Unsloth for `unsloth start claude --app`; stop it in "
                    "that terminal (Ctrl+C).",
                )
            return recover(revoke, quit_timeout)
        notes = _switch_back(live.state, quit_timeout, revoke)
        _stop(live)
    logger.info("Claude Desktop switched back to its own profile.")
    return notes


def _stop(live: _Live) -> None:
    global _live
    try:
        live.gateway.stop()
    finally:
        _live = None
        live.locks.close()


def shutdown(revoke: Optional[Callable] = None) -> None:
    """Studio is quitting: switch Claude back now; anything left is recovered on the next start."""
    with _lock:
        if _live is None:
            return
        try:
            for note in disconnect(revoke, quit_timeout = SHUTDOWN_QUIT_TIMEOUT):
                logger.info("Claude Desktop: %s", note)
        except (ClaudeDesktopError, OSError):
            # Leave the journal for recovery after the app has actually closed.
            if _live is not None:
                (revoke or revoke_key)(_live.state)
                _stop(_live)
            logger.warning("Claude Desktop restoration deferred until Studio restarts.")
