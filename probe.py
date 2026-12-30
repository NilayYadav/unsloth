import ctypes, importlib.util, os, subprocess, sys, time

spec = importlib.util.spec_from_file_location("claude_desktop", sys.argv[1])
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)
real_run = subprocess.run
captured = {}


def say(*a):
    print(*a, flush=True)


def spy(cmd, **kw):
    r = real_run(cmd, **kw)
    if "Win32_Process" in str(cmd[-1]):
        captured.update(cmd=cmd, kw=kw)
        say("  launch rc", r.returncode, "stderr", (r.stderr or b"")[-800:])
    return r


def alive():
    time.sleep(4)
    try:
        return d.pids()
    except OSError as e:
        return repr(e)


def cleanup():
    real_run(["taskkill", "/F", "/IM", "claude.exe"], capture_output=True)
    time.sleep(1)


say("windows", sys.getwindowsversion(), "admin", ctypes.windll.shell32.IsUserAnAdmin(), "user", os.environ.get("USERNAME"))
say("app", d._windows_app())
d.subprocess.run = spy
say("[1] main's open_app(131072), unmodified")
try:
    d.open_app(131072)
    say("  OK, pids", alive())
except OSError as e:
    say("  FAIL", e)
cleanup()
d.subprocess.run = real_run

script = captured["cmd"][-1]
shown = script.replace(
    "if ($result.ReturnValue -ne 0) { exit 1 }",
    "Write-Output ('ReturnValue=' + $result.ReturnValue + ' pid=' + $result.ProcessId)",
)
noenv = shown.replace("ProcessStartupInformation = $startup", "")
env = captured["kw"]["env"]
cases = {
    "[2] same script, printing ReturnValue": (shown, env),
    "[3] without the custom environment": (noenv, env),
    "[4] with a 12k-char variable": (shown, {**env, "BIGVAR": "x" * 12000}),
    "[5] notepad instead of Claude": (shown, {**env, "UNSLOTH_DESKTOP_COMMAND": r"C:\Windows\System32\notepad.exe"}),
}
for name, (s, e) in cases.items():
    r = real_run([*captured["cmd"][:-1], s], env=e, capture_output=True, text=True, errors="replace", timeout=40)
    say(name, "\n  rc", r.returncode, r.stdout.strip(), r.stderr.strip()[-600:], "pids", alive())
    cleanup()
exe = (d._windows_app() or [""])[0]
say("[6] direct CreateProcess")
try:
    p = subprocess.Popen([exe])
    say("  started", p.pid, "pids", alive())
except OSError as e:
    say("  FAIL", e)
cleanup()
say(real_run(["icacls", exe], capture_output=True, text=True, errors="replace").stdout)

say("[7] normal Windows app activation (AppsFolder)")
r = real_run(["powershell", "-NoProfile", "-Command", "$p = Get-AppxPackage Claude; Start-Process ('shell:AppsFolder\\' + $p.PackageFamilyName + '!Claude')"], capture_output=True, text=True, errors="replace", timeout=40)
say("  rc", r.returncode, r.stderr.strip()[-300:], "pids", alive())
cleanup()
