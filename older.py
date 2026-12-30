"""Older Claude installs: main and the fix must behave the same."""
import importlib.util, os, subprocess, sys, time
from pathlib import Path
import psutil

say = lambda *a: print(*a, flush=True)
say("windows", sys.getwindowsversion().build)
for name in ("main_mod", "fixed"):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / f"{name}.py")
    d = importlib.util.module_from_spec(spec); spec.loader.exec_module(d)
    say(f"[{name}] found:", d._windows_app())
    try:
        d.open_app(131072); say("   opened")
    except OSError as e:
        say("   error:", e)
    for _ in range(20):
        time.sleep(1)
        if d.pids(): break
    time.sleep(4)
    say("   running:", bool(d.pids()))
    for pid in d.pids():
        try:
            q = psutil.Process(pid)
            if not any(a.startswith("--type=") for a in q.cmdline()):
                say("   settings:", q.environ().get("CLAUDE_CODE_MAX_CONTEXT_TOKENS"), q.exe())
        except psutil.Error:
            pass
    subprocess.run(["taskkill", "/F", "/IM", "claude.exe"], capture_output=True); time.sleep(2)
