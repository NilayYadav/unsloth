"""Studio through its own login page and Settings > Agents, as a user."""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright

arm, out = sys.argv[1], Path("shots"); out.mkdir(exist_ok=True)
venv = Path.home() / ".unsloth/studio/unsloth_studio"
PW = os.environ["UI_PW"]; URL = "http://127.0.0.1:8901"
say = lambda *a: print(*a, flush=True)


def api(path, body=None, token=None):
    r = urllib.request.Request(URL + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})})
    return json.loads(urllib.request.urlopen(r, timeout=400).read())


def claude():
    r = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-Process claude -ErrorAction SilentlyContinue | ? Path -like '*WindowsApps*' | % Id"], capture_output=True, text=True)
    return r.stdout.split()


def studio():
    log = open(f"studio-{arm}.log", "a")
    first = Path("password-set"); env = dict(os.environ)
    if not first.exists():
        env["UNSLOTH_STUDIO_PASSWORD"] = PW; first.touch()
    p = subprocess.Popen([str(venv / "Scripts/unsloth.exe"), "studio", "-H", "127.0.0.1", "-p", "8901"], stdout=log, stderr=log, stdin=-3, env=env)
    for _ in range(180):
        try:
            api("/api/health"); return p
        except Exception:
            if p.poll() is not None:
                break
            time.sleep(1)
    raise SystemExit("studio did not start")


def load():
    t = api("/api/auth/login", {"username": "unsloth", "password": PW})["access_token"]
    api("/api/inference/load", {"model_path": "unsloth/Qwen3.5-0.8B-GGUF", "gguf_variant": "Q4_K_M", "max_seq_length": 65536}, t)


p = studio(); load()
with sync_playwright() as pw:
    page = pw.chromium.launch().new_page(viewport={"width": 1280, "height": 800})

    def card_():
        page.goto(URL)
        try:
            page.locator("#password").wait_for(timeout=8000)
            page.fill("#password", PW); page.keyboard.press("Enter")
        except Exception:
            pass
        page.wait_for_url("**/chat**", timeout=60000); page.wait_for_timeout(3000)
        for _ in range(4):
            page.keyboard.press("Control+,")
            try:
                page.get_by_test_id("settings-tab-agents").first.click(timeout=4000); break
            except Exception:
                pass
        c = page.get_by_test_id("claude-desktop-card"); c.wait_for(timeout=30000); c.scroll_into_view_if_needed()
        return c

    def step(name, c, button, done):
        c.get_by_role("button", name=button, exact=True).click()
        if button == "Disconnect":
            try:
                page.get_by_role("alertdialog").get_by_role("button", name="Disconnect").click(timeout=8000)
            except Exception:
                say("   no quit prompt")
        end = time.time() + 60
        while time.time() < end and "Couldn't" not in c.inner_text() and "Could not" not in c.inner_text() and [b.inner_text() for b in c.get_by_role("button").all()] != done:
            page.wait_for_timeout(500)
        page.wait_for_timeout(3000)
        page.screenshot(path=str(out / f"{arm}-{name}.png"))
        say(f"[{arm}] {name}:", c.inner_text().replace("\n", " | "), "| claude open:", bool(claude()))

    c = card_()
    page.screenshot(path=str(out / f"{arm}-0-before.png"))
    step("1-connect", c, "Connect", ["Disconnect"])
    if arm == "fixed":
        subprocess.run(["taskkill", "/F", "/IM", "claude.exe"], capture_output=True); time.sleep(2)
        c = card_(); step("2-reopen", c, "Open", ["Disconnect"])
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True); time.sleep(5)
        say("[fixed] 3-studio-killed: claude open:", bool(claude()))
        p = studio(); load(); c = card_()
        step("4-disconnect", c, "Disconnect", ["Connect"])
        lib = Path(os.environ["LOCALAPPDATA"]) / "Claude-3p/configLibrary"
        say("   profile files left:", [f.name for f in lib.glob("*")] if lib.is_dir() else [])
subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
subprocess.run(["taskkill", "/F", "/IM", "claude.exe"], capture_output=True)
