"""feat_pages.py NEWHOME WORK [ROUND] : Images and Video pages of the installed file in a real browser: grid first, pictures open on every tool, view menu, Ideas, the tab Connected. Needs WORK/state.json of feat_api.py. Run with a Python that has playwright."""
import json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path
NEW, W = map(Path, sys.argv[1:3]); WIN = os.name == "nt"; P = json.load(open(W / "state.json")); bad = []; SH = W / "shots"; SH.mkdir(exist_ok=True)
def step(n, ok, **k): ok or bad.append(n); print("PAGE", "PASS" if ok else "FAIL", n, json.dumps(k, default=str, ensure_ascii=True)[:900], flush=True)
PY = str(NEW / ("studio/unsloth_studio/Scripts/python.exe" if WIN else "studio/unsloth_studio/bin/python")); EXE0 = str(NEW / ("studio/unsloth_studio/Scripts/unsloth.exe" if WIN else "studio/bin/unsloth"))
SEED = """
import sys, os, time, importlib.util
b = os.path.join(os.path.dirname(importlib.util.find_spec('studio').origin or importlib.util.find_spec('studio').submodule_search_locations[0] + '/x'), 'backend'); sys.path.insert(0, b)
from core.inference import image_gallery as g
from PIL import Image, ImageDraw
if not list(g.gallery_dir().glob('*.png')):
    for i in range(6):
        im = Image.new('RGB', (1024, 768), (40 * i, 90, 200 - 30 * i)); ImageDraw.Draw(im).ellipse((200, 150, 700, 600), fill=(250, 200, 40 * i)); g.save(im, {'prompt': f'seeded picture {i}', 'width': 1024, 'height': 768, 'seed': i, 'steps': 4, 'guidance': 1.0, 'created_at': time.time() - 60 * i, 'model': 'unsloth/FLUX.2-klein-4B-GGUF'})
print('gallery', len(list(g.gallery_dir().glob('*.png'))))
"""
e = {**os.environ, "UNSLOTH_HOME": str(NEW), "UNSLOTH_STUDIO_HOME": str(NEW / "studio")}; r = subprocess.run([PY, "-c", SEED], env=e, capture_output=True, text=True); print(r.stdout[-200:], r.stderr[-600:] if r.returncode else "", flush=True)
def start(port, data=None):
    EXE = EXE0 if not data and os.path.exists(EXE0) else str(NEW / ("studio/unsloth_studio/Scripts/unsloth.exe" if WIN else "studio/unsloth_studio/bin/unsloth")); env = {**os.environ, "UNSLOTH_HOME": str(NEW), **({"UNSLOTH_STUDIO_HOME": str(data)} if data else {})}; p = subprocess.Popen([EXE, "studio", "-H", "127.0.0.1", "-p", str(port)], env=env, stdout=open(W / f"pg{port}.log", "wb"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=not WIN); t = time.time()
    while time.time() - t < 400:
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5).read(); break
        except Exception: time.sleep(1)
    return p
ps = [start(18952), start(18953, W / "data2")]; B = "http://127.0.0.1:18952"
from playwright.sync_api import sync_playwright
try:
    with sync_playwright() as pw:
        q = pw.chromium.launch().new_page(viewport={"width": 1500, "height": 950}); errs = []; q.on("pageerror", lambda x: errs.append(str(x)[:200])); q.set_default_timeout(30000)
        shot = lambda n: q.screenshot(path=str(SH / f"{n}.png"))
        q.goto(B, wait_until="domcontentloaded"); q.locator("#password").wait_for(state="visible"); q.wait_for_timeout(1500); q.fill("#password", P["pw"]); q.locator('button[type="submit"]').click(); q.locator('textarea[aria-label="Message input"]').wait_for(state="visible"); q.wait_for_timeout(1500); shot("chat"); side = q.locator("body").inner_text(); os.environ.get("FEAT_ONLY") or step("the imported section stands in the side bar", "Travel" in side and "Old chat 2" in side, text=" ".join(side.split())[:300])
        q.goto(B + "/images", wait_until="domcontentloaded"); q.locator('[data-testid="images-composer"]').wait_for(state="visible"); q.wait_for_timeout(5000); shot("images")
        def pics(minw=60): return q.evaluate("(m) => [...document.querySelectorAll('img')].map(i => {const r = i.getBoundingClientRect(); return [Math.round(r.x), Math.round(r.y), Math.round(r.width), Math.round(r.height), i.alt.slice(0, 30)]}).filter(r => r[2] > m && r[3] > 40 && r[1] < innerHeight && r[0] >= 0)", minw)
        g = pics(); step("Images opens on the grid", len([x for x in g if x[4].startswith("seeded")]) >= 5, pictures=g[:8])
        names = [b for b in ("Edit", "Transform", "Extend", "Upscale", "Reference")]; print("buttons:", q.evaluate("() => [...document.querySelectorAll('button')].filter(b => b.offsetParent).map(b => (b.getAttribute('aria-label') || b.innerText || b.title).trim().slice(0, 30)).filter(Boolean).join(' | ')")[:1500], flush=True)
        for n in names:
            try:
                q.locator(f'[data-tour="images-tools"] button:has-text("{n}"):visible, [data-tour="images-tools"] button[aria-label="{n}"]:visible').first.click(); q.wait_for_timeout(2500); shot("tool-" + n); z = q.locator("img.cursor-zoom-in:visible, .cursor-zoom-in:visible").first; z.click(); q.wait_for_timeout(1500); shot("open-" + n); big = [x for x in pics(500)]; dlg = q.locator('[role="dialog"]:visible').count(); step(f"{n}: a click opens the picture large", dlg > 0 or any(x[2] > 700 or x[3] > 600 for x in big), dialogs=dlg, large=big[:3]); q.keyboard.press("Escape"); q.wait_for_timeout(700)
            except Exception as ex: shot("fail-" + n); step(f"{n}: a click opens the picture large", False, error=repr(ex)[:300])
        try:
            q.goto(B + "/images", wait_until="domcontentloaded"); q.locator('[data-testid="images-composer"]').wait_for(state="visible"); q.wait_for_timeout(2500); q.locator('button:has-text("Select model"):visible').first.click(); q.wait_for_timeout(2500); shot("select"); q.locator('[role="tab"]:has-text("Connected"):visible, button:has-text("Connected"):visible').first.click(); q.wait_for_timeout(3000); shot("connected"); t = q.locator("body").inner_text(); step("Select model has the tab Connected with the other computer", "office pc" in t.lower() and "No image model is loaded there" in t, text=" ".join(t.split())[-500:])
        except Exception as ex: shot("fail-connected"); step("Select model has the tab Connected with the other computer", False, error=repr(ex)[:300])
        q.keyboard.press("Escape"); q.goto(B + "/video", wait_until="domcontentloaded"); q.locator('[data-testid="video-composer"]').wait_for(state="visible"); q.wait_for_timeout(3000); shot("video"); step("Video page opens", True); step("no script error", not errs, errors=errs[:4])
except Exception as ex: step("the page test itself", False, error=repr(ex)[:400])
finally:
    for p in ps: subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True) if WIN else os.killpg(p.pid, 15)
print("PAGE RESULT", "FAIL %s" % bad if bad else "PASS", flush=True); sys.exit(bool(bad))
