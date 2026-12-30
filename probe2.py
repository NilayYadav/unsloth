import ctypes, importlib.util, os, subprocess, sys, time
from ctypes import wintypes as w
import psutil

spec = importlib.util.spec_from_file_location("claude_desktop", sys.argv[1])
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)
run = subprocess.run
say = lambda *a: print(*a, flush=True)
alias = d._local_app_data() / "Microsoft" / "WindowsApps" / "Claude_pzs8sxrjxfjjc" / "claude-desktop.exe"
short = alias.parent.parent / alias.name


def in_kill_job():
    class B(ctypes.Structure):
        _fields_ = [("a", w.LARGE_INTEGER), ("b", w.LARGE_INTEGER), ("flags", w.DWORD), ("c", ctypes.c_size_t),
                    ("d", ctypes.c_size_t), ("e", w.DWORD), ("f", ctypes.c_size_t), ("g", w.DWORD), ("h", w.DWORD)]
    class E(ctypes.Structure):
        _fields_ = [("basic", B), ("io", ctypes.c_ulonglong * 6), ("m", ctypes.c_size_t * 4)]
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = w.HANDLE
    k.GetCurrentProcess.restype = w.HANDLE
    k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    job = k.CreateJobObjectW(None, None)
    e = E(); e.basic.flags = 0x2000
    assert k.SetInformationJobObject(job, 9, ctypes.byref(e), ctypes.sizeof(e)), ctypes.get_last_error()
    assert k.AssignProcessToJobObject(job, k.GetCurrentProcess()), ctypes.get_last_error()


SCRIPT = """
$ErrorActionPreference = 'Stop'
$command = $env:UNSLOTH_DESKTOP_COMMAND
Remove-Item Env:UNSLOTH_DESKTOP_COMMAND
$startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{
  CreateFlags = [uint32]1024
  EnvironmentVariables = [string[]](Get-ChildItem Env: | ForEach-Object { $_.Name + '=' + $_.Value })
}
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $command; ProcessStartupInformation = $startup }
Write-Output ('ReturnValue=' + $r.ReturnValue)
"""
WMI = {
    "wmi-alias": f'"{alias}"',
    "wmi-alias-short": f'"{short}"',
    "wmi-cmd-start": f'cmd.exe /d /c start "" "{alias}"',
    "wmi-powershell": f"powershell -NoProfile -WindowStyle Hidden -Command \"Start-Process '{alias}'\"",
}


def launch(name):
    env = {**os.environ, **d.CACHE_ENV, **d.context_env(131072)}
    if name == "main":
        d.open_app(131072)
    elif name in WMI:
        r = run(["powershell", "-NoProfile", "-NonInteractive", "-Command", SCRIPT], env={**env, "UNSLOTH_DESKTOP_COMMAND": WMI[name]},
                capture_output=True, text=True, errors="replace", timeout=40)
        say("  ", r.stdout.strip(), r.stderr.strip()[-300:])
    elif name == "direct-alias":
        say("   pid", subprocess.Popen([str(alias)], env=env, stdin=-3, stdout=-3, stderr=-3).pid)
    elif name == "appsfolder":
        run(["explorer.exe", "shell:AppsFolder\\Claude_pzs8sxrjxfjjc!Claude"], env=env, timeout=30)


if len(sys.argv) > 2:
    in_kill_job()
    try:
        launch(sys.argv[2])
    except OSError as e:
        say("   FAIL", e)
    time.sleep(5)
    os._exit(0)

say("windows", sys.getwindowsversion().build, "admin", ctypes.windll.shell32.IsUserAnAdmin(), "user", os.environ.get("USERNAME"))
say("alias exists", os.path.lexists(alias), os.path.lexists(short), os.listdir(alias.parent.parent) if alias.parent.parent.is_dir() else None)
for name in ["main", *WMI, "direct-alias", "appsfolder"]:
    say(f"[{name}]")
    say(run([sys.executable, __file__, sys.argv[1], name], capture_output=True, text=True, errors="replace", timeout=70).stdout.rstrip())
    time.sleep(3)
    pids = d.pids()
    say("   alive after Studio's job closed:", bool(pids), len(pids))
    for pid in pids:
        try:
            p = psutil.Process(pid)
            if not any(a.startswith("--type=") for a in p.cmdline()):
                e = p.environ()
                say("   main env:", e.get("CLAUDE_CODE_MAX_CONTEXT_TOKENS"), e.get("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"), e.get("CLAUDE_CODE_ATTRIBUTION_HEADER"))
        except psutil.Error as e:
            say("   ", type(e).__name__)
    run(["taskkill", "/F", "/IM", "claude.exe"], capture_output=True)
    time.sleep(1)
