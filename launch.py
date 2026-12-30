"""Normal/admin account: fixed module, Studio's own kill-on-close job, and the desktop app's taskkill /T."""
import ctypes, importlib.util, os, subprocess, sys, time
from pathlib import Path
import psutil

here = Path(__file__).parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, here / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


d = load("fixed")
say = lambda *a: print(*a, flush=True)
if len(sys.argv) > 1:
    if "job" in sys.argv:
        life = load("process_lifetime")
        life._install_windows_job() if hasattr(life, "_install_windows_job") else life.initialize()
        say("   job:", life._win_job_status)
    if sys.argv[1] == "fixed":
        d.open_app(131072)
    elif sys.argv[1] == "direct":
        subprocess.Popen([d._windows_app()[-1]], stdin=-3, stdout=-3, stderr=-3)
    else:
        subprocess.Popen(["notepad.exe"])
    say("   launched")
    time.sleep(6 if "job" in sys.argv else 60)
    os._exit(0)


def alive(name):
    if name != "notepad":
        return d.pids()
    return [p.pid for p in psutil.process_iter(["name"]) if (p.info["name"] or "").lower() == "notepad.exe"]


say("windows", sys.getwindowsversion().build, "admin", ctypes.windll.shell32.IsUserAnAdmin(), "found", d._windows_app())
for name, how in [("fixed", "job"), ("notepad", "job"), ("fixed", "tree"), ("direct", "tree")]:
    say(f"[{name}, Studio closed by {how}]")
    p = subprocess.Popen([sys.executable, __file__, name, how])
    if how == "job":
        p.wait(60)
    else:
        time.sleep(12)
        say("   open before:", bool(alive(name)))
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
    time.sleep(3)
    pids = alive(name)
    say("   STILL OPEN:", bool(pids))
    for pid in pids if name != "notepad" else []:
        try:
            q = psutil.Process(pid)
            if not any(a.startswith("--type=") for a in q.cmdline()):
                e = q.environ()
                say("   settings:", e.get("CLAUDE_CODE_MAX_CONTEXT_TOKENS"), e.get("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"), e.get("CLAUDE_CODE_ATTRIBUTION_HEADER"))
        except psutil.Error:
            pass
    subprocess.run(["taskkill", "/F", "/IM", "claude.exe", "/IM", "notepad.exe"], capture_output=True)
    time.sleep(1)
