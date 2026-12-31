import json, re, time
WORDS = "river harbour engine garden silver window letter market bridge castle mountain copper forest signal".split()
say = lambda i, n=3: " ".join(WORDS[(i * 7 + j * 5 + i // 13) % len(WORDS)] for j in range(n))
import base64, os
def fontfile():
    f = "studio/frontend/public/fonts/FiraCode-VariableFont_wght.ttf"; f = f if os.path.exists(f) else os.path.join(os.environ["WORKSPACE"], "wt_settings", f); b = open(f, "rb").read(); return base64.b64encode(b + bytes(750000 - len(b))).decode()
FONTS = "(() => { const dataUrl = 'data:font/ttf;base64," + fontfile() + "'; if (!localStorage.getItem('unsloth_appearance_customization')) localStorage.setItem('unsloth_appearance_customization', JSON.stringify({ state: { customization: { importedFonts: ['Plan One', 'Plan Two', 'Plan Three'].map((name) => ({ name, dataUrl })) } }, version: 10 })); })();"
tab = lambda t: "localStorage.setItem('unsloth_settings_active_tab', '%s');" % t
kept = "JSON.parse(localStorage.getItem('unsloth_appearance_customization') || '{}').state?.customization"
def fonts(p): print("   fonts", p.evaluate(f"({kept}?.importedFonts || []).map((f) => f.name + ' ' + f.dataUrl.length)"), "loaded", p.evaluate("[...document.fonts].filter((f) => /Plan/.test(f.family)).map((f) => f.status)"), "sidebar rows", p.locator("[data-slot=sidebar] a:visible, [data-slot=sidebar] button:visible").count(), "dialog", p.get_by_role("dialog").count())
def grab(name):
    def ready(p):
        fonts(p); s = p.get_by_role("slider", name=name).first; s.scroll_into_view_if_needed(); p.wait_for_timeout(400); b = s.bounding_box(); p.bx, p.by = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2; print("   slider", name, s.get_attribute("aria-valuenow")); p.mouse.move(p.bx, p.by); p.mouse.down(); p.s = s
    return ready
def pull(sign, last, read):
    def step(p, i):
        p.mouse.move(p.bx + sign * 2 * (i + 1), p.by)
        if i == last: p.mouse.up(); p.wait_for_timeout(300); print("   dragged to", p.s.get_attribute("aria-valuenow"), "stored", p.evaluate(read))
    return step
drag = lambda name, key, init, sign=1: dict(route="/settings", init=init, ready=grab(name), step=pull(sign, 29, f"{kept}?.{key}"), steps=30, gap=90)
def toggle(p): fonts(p); p.s = p.get_by_role("dialog").get_by_role("switch"); print("   switches", p.s.count(), p.s.first.get_attribute("aria-label")); p.s.first.scroll_into_view_if_needed()
# Library with 5,000 items in 40 folders
PNG = __import__("base64").b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
def many(p):
    now = 1767000000000; out = []
    for i in range(5000):
        pic = i % 2 == 1; name = f"{say(i)} {i}" + (".png" if pic else ".txt")
        out.append(dict(id=("image" if pic else "upload") + f":copy{i}", name=name, fileName=name, source="generated" if pic else "uploaded", contentType="image/png" if pic else "text/plain", sizeBytes=1000 + i, createdAt=now + i * 60000, updatedAt=now + i * 60000, fileUrl="/api/library/uploads/x/file", threadId=None, threadTitle=None, textOnly=False, favorite=i % 50 == 0, folderId=f"f{i % 8}" if i % 5 == 0 else None, openedAt=None, model=None, media=dict(width=512, height=512, durationS=None, prompt=say(i)) if pic else None))
    text = json.dumps(dict(items=out, folders=[dict(id=f"f{i}", name=f"Folder {i}", parentId=None, createdAt=now, updatedAt=now) for i in range(40)])); p.sent = [0]
    def write(r): p.sent[0] += 1; r.fulfill(json={"id": "x", "ids": [], "versions": []})
    p.route("**/api/library", lambda r: r.fulfill(body=text, content_type="application/json") if r.request.method == "GET" else r.fallback()); p.route("**/api/library/items/thumbnail*", lambda r: r.fulfill(body=PNG, content_type="image/png")); p.route("**/api/library/items", write); p.route("**/api/library/items/delete", write)
LIST = "localStorage.setItem('unsloth_library_view', JSON.stringify({ state: { view: 'list' }, version: 0 }));"
def built(p):
    n = -1
    for _ in range(60):
        m = p.locator("main [role=checkbox]").count()
        if m == n: break
        n = m; p.wait_for_timeout(1500)
    print("   checkboxes drawn", n, "title", p.locator("main h1, main nav").first.inner_text().replace("\n", " "))
BAR = lambda p: p.locator("[role=toolbar][data-bottom-bar]")
tick = lambda p, i: p.evaluate("(i) => document.querySelectorAll('main [role=checkbox]')[i].click()", i)
def ticked(p): built(p); tick(p, 3); p.wait_for_timeout(500); print("   bar", BAR(p).get_attribute("aria-label"))
def ticks(p, i):
    tick(p, 6 + i * 3)
    if i == 9: p.wait_for_timeout(300); print("   bar", BAR(p).get_attribute("aria-label"), "| buttons", BAR(p).get_by_role("button").evaluate_all("(b) => b.map((e) => e.textContent + (e.disabled ? ' off' : ''))"))
NAMES = ["Images", "Folders", "All", "Favorites", "Suggested", "Images", "Folders", "All"]
def tabs(p, i): p.get_by_role("navigation", name=re.compile("Library", re.I)).get_by_role("button", name=NAMES[i % 8], exact=True).click(); p.wait_for_timeout(250); i > 5 and print("   tab", NAMES[i % 8], "active", p.locator("main nav [aria-current=page]").first.inner_text(), "last", p.evaluate("JSON.parse(localStorage.getItem('unsloth_library_settings')).state.lastTab"))
def tabready(p): print("   tabs", p.locator("main nav button").all_inner_texts())
def allof(p): built(p); p.evaluate("document.activeElement?.blur()"); p.keyboard.press("Control+a"); p.wait_for_timeout(800); print("   bar", BAR(p).get_attribute("aria-label"))
def remove(p, i):
    if i == 0: BAR(p).get_by_role("button", name="Delete").click()
    if i == 1: print("   asks", p.locator("[role=alertdialog],[role=dialog]").last.inner_text()[:80].replace("\n", " ")); p.locator("[role=alertdialog],[role=dialog]").last.get_by_role("button", name="Delete").click(); p.wait_for_timeout(2500); print("   left", p.locator("main [role=checkbox]").count(), p.locator("main h2").all_inner_texts()[:2], "bar", BAR(p).count())
def move(p, i):
    if i == 0: b = BAR(p).get_by_role("button"); b.nth(b.count() - 2).click()
    if i == 1: p.get_by_role("menuitem", name="Move").first.press("ArrowRight")
    if i == 2: print("   targets", p.get_by_role("menuitem").count()); p.get_by_role("menuitem", name="Folder 39", exact=True).press("Enter"); p.wait_for_timeout(2500); print("   left", p.locator("main [role=checkbox]").count(), "toast", p.locator("[data-sonner-toast]").all_inner_texts())
# 2,000 chats
def chats(p):
    def h(r):
        if r.request.method != "GET": return r.fallback()
        d = r.fetch().json(); own = d["threads"]
        for i in range(2000 if own else 0): x = json.loads(json.dumps(own[i % len(own)])); x["id"] = f"copy{i}"; x["title"] = f"Copy {say(i, 5)} {i}"; x["createdAt"] = x["updatedAt"] = 1700000000000 + i * 3600000; d["threads"].append(x)
        r.fulfill(json=d)
    p.route(re.compile(r"/api/chat/threads(\?.*)?$"), h)
def chatready(p): b = p.locator("main input:visible").first; b.click(); print("   chats page", p.locator("main nav [aria-current=page]").first.inner_text(), "checkboxes", p.locator("main [role=checkbox]").count(), "box", b.get_attribute("placeholder"))
Q = "copper forest"
def query(p, i): p.keyboard.type(Q[i]); i == len(Q) - 1 and (p.wait_for_timeout(700), print("   found", p.locator("main [role=checkbox]").count()))
# log
def log(p):
    n = [0]; line = lambda k: f"2026-01-01 10:00:{k % 60:02d} \x1b[32mINFO\x1b[0m server.request path=/api/thing/{k} status=200 took={k % 97}ms {say(k, 8)}"
    p.route("**/api/settings/debug/logs/sources*", lambda r: r.fulfill(json=dict(sources=[dict(id="server:1", family="server", label="server.log", realpath="/tmp/server.log", size_bytes=1, modified_at=1, is_current=True)], default_source_id="server:1", matched_source_id=None, file_logging_disabled=False, log_root="/tmp")))
    def h(r):
        if "/sources" in r.request.url or "/export" in r.request.url: return r.fallback()
        m = re.search("cursor=([0-9]+)", r.request.url); a = int(m[1]) if m else 0; n[0] = a + (20 if m else 2000); r.fulfill(json=dict(status="ok", source_id="server:1", realpath="/tmp/server.log", lines=[line(k) for k in range(a, n[0])], cursor=str(n[0]), reset=a == 0))
    p.route(re.compile(r"/api/settings/debug/logs(\?.*)?$"), h)
def logs(p): t = p.get_by_test_id("debug-log-pane"); print("   log", p.get_by_test_id("debug-log-line-count").inner_text(), "chars", t.evaluate("(e) => e.textContent.length"))
# archived pictures
def art(i):
    import io; from PIL import Image, ImageDraw
    w, h = (1536, 640) if i % 4 == 3 else (640, 1536) if i % 4 == 2 else (1024, 1024); im = Image.merge("RGB", [Image.linear_gradient("L").resize((w, h)), Image.radial_gradient("L").resize((w, h)), Image.effect_noise((w, h), 40)]); d = ImageDraw.Draw(im); [d.ellipse((k * w // 9, (k * 37 + i * 50) % h, k * w // 9 + 160, (k * 37 + i * 50) % h + 160), fill=(40 * k % 255, 20 * i % 255, 200 - 20 * k)) for k in range(9)]
    b = io.BytesIO(); im.save(b, "PNG"); t = io.BytesIO(); im.thumbnail((256, 256), Image.LANCZOS); im.save(t, format="WEBP", quality=85, method=4); return b.getvalue(), t.getvalue()
ART = []
def shelf(p):
    if not ART: ART.extend(art(i) for i in range(20))
    p.bytes = [0]
    def file(r):
        big, small = ART[int(re.search("/pic([0-9]+)/", r.request.url)[1])]; body = small if "thumb=" in r.request.url else big; p.bytes[0] += len(body); r.fulfill(body=body, content_type="image/webp" if body is small else "image/png")
    p.route(re.compile(r"/api/inference/images/gallery/pic[0-9]+/file"), file)
    p.route(re.compile(r"/api/inference/images/gallery\?.*archived=true"), lambda r: r.fulfill(json=dict(images=[dict(id=f"pic{i}", prompt=say(i, 5), created_at=1767000000 + i, url=f"/api/inference/images/gallery/pic{i}/file", width=1024, height=1024, archived=True) for i in range(20)], has_more=False)))
def openshelf(p): d = p.get_by_role("dialog"); b = d.get_by_role("button", name=re.compile("archived images", re.I)); print("   openers", b.count()); p.s = b.first
def shelfopen(p, i): p.s.click(); p.wait_for_timeout(6000); print("   tiles", p.locator("[role=dialog] img[src^=blob]").evaluate_all("(e) => e.map((x) => x.naturalWidth + 'x' + x.naturalHeight + ' in ' + x.clientWidth)"), "bytes", p.bytes[0])
# hidden window
HIDE = "(h) => { for (const [k, v] of [['hidden', h], ['visibilityState', h ? 'hidden' : 'visible']]) Object.defineProperty(document, k, { configurable: true, get: () => v }); document.dispatchEvent(new Event('visibilitychange')); }"
STT = "localStorage.setItem('unsloth_voice_settings', JSON.stringify({ state: { dictationEngine: 'model' }, version: 99 }));"
def stt(p):
    def h(r):
        d = r.fetch().json(); m = re.search(r"[?&]model=([^&]*)", r.request.url); m = __import__("urllib.parse", fromlist=["x"]).unquote(m[1]) if m else d.get("default_model")
        for e in ("transformers", "gguf", "mtmd", "audiocpp"):
            if d.get(e): d[e].update(available=True, loaded_model=m, loaded_variant=None, loading=False, device="cpu", keep_alive_seconds=2, downloaded_models=[m])
        r.fulfill(json=d)
    p.route("**/api/inference/audio/stt/status*", h)
polls = lambda p: p.evaluate("performance.getEntriesByType('resource').filter((e) => /inference\\/status|stt\\/status/.test(e.name)).length")
def hidden(p, i):
    if i == 0: p.evaluate("performance.setResourceTimingBufferSize(5000)"); p.evaluate(HIDE, True); p.was = polls(p)
    p.wait_for_timeout(6000)
    if i == 2: n = polls(p) - p.was; p.evaluate(HIDE, False); p.wait_for_timeout(1200); print("   polls while hidden", n, "right after showing", polls(p) - p.was - n)
heading = lambda p: print("   tab", p.get_by_role("dialog").locator("h1").first.inner_text())
# a long note
def note(p):
    def h(r): d = r.fetch(); r.fulfill(response=d, body=("the quick fox " * 64000), content_type="text/plain") if d.status == 200 else r.fulfill(response=d)
    p.route("**/api/library/items/file*", h); p.route("**/api/library/items/download*", h); p.route("**/api/library/uploads/*/file*", h)
def noteready(p): p.locator("main button[aria-label*='.txt'], main button[aria-label*='txt']").first.click(); p.wait_for_timeout(2500); print("   dialogs", p.get_by_role("dialog").count(), "fields", p.locator("textarea:visible").count()); t = p.locator("textarea:visible").first; t.click(); print("   note", t.evaluate("(e) => e.value.length"))
DEVICE = "window.queryLocalFonts = async () => Array.from({ length: 600 }, (_, i) => ({ family: 'Face ' + i }));"
def press(name):
    def ready(p): fonts(p); p.s = p.get_by_role("slider", name=name).first; p.s.scroll_into_view_if_needed(); p.s.focus(); print("   slider", name, p.s.get_attribute("aria-valuenow"))
    return ready
def key(last, read):
    def step(p, i): p.keyboard.press("ArrowRight"); i == last and (p.wait_for_timeout(300), print("   now", p.s.get_attribute("aria-valuenow"), "stored", p.evaluate(read)))
    return step
def sw(p): fonts(p); d = p.get_by_role("dialog"); p.s = d.get_by_role("switch", name=re.compile("pointer|cursor", re.I)); n = p.s.count(); n or print("   names", d.get_by_role("switch").evaluate_all("(e) => e.map((x) => x.outerHTML.slice(0, 160))")); p.s = p.s.first if n else d.get_by_role("switch").last; p.s.scroll_into_view_if_needed(); print("   switch", n, p.s.evaluate("(e) => (e.parentElement.parentElement.innerText || '').slice(0, 60)"))
def fontkeys(p, i):
    rows = p.locator("[data-slot=command-item]"); see = lambda: rows.evaluate_all("(e) => { const s = e.find((x) => x.dataset.selected === 'true'), l = s?.closest('[data-slot=command-list]'); return [e.length, s?.innerText, l && Math.round(s.getBoundingClientRect().top - l.getBoundingClientRect().top), l && Math.round(l.scrollTop), l && Math.round(l.scrollHeight), s?.getBoundingClientRect().height]; }")
    if i in (0, 4): p.s.click(); p.wait_for_timeout(700)
    if i == 1: p.keyboard.press("End"); p.wait_for_timeout(300)
    if i == 2: [p.keyboard.press("ArrowUp") for _ in range(12)]; p.wait_for_timeout(300)
    if i == 3: p.keyboard.press("Escape"); return
    if i == 5: p.keyboard.type("Face 59"); p.wait_for_timeout(300)
    if i == 6: [p.keyboard.press("Backspace") for _ in range(7)]; p.keyboard.press("End"); p.wait_for_timeout(500)
    print("   menu", i, see())
def chatsaway(p, i):
    if i == 0: p.evaluate(HIDE, True)
    p.wait_for_timeout(31000); p.evaluate(HIDE, False); p.wait_for_timeout(500)
def fontmenu(p, i):
    if i % 2 == 0: p.s.click(); p.wait_for_timeout(600); i == 0 and print("   rows", p.locator("[data-slot=command-item]").count(), "heights", p.locator("[data-slot=command-item]").evaluate_all("(e) => [...new Set(e.map((x) => x.getBoundingClientRect().height))]"))
    else: p.keyboard.press("Escape"); p.wait_for_timeout(300)
def fontready(p): p.s = p.get_by_role("dialog").get_by_role("button", name="UI font").first; p.s.scroll_into_view_if_needed(); print("   font button", p.s.count())
LIB = dict(routes=many, wait=6000)
PLAN = {
 "outline key, 3 fonts": dict(route="/settings", init=tab("appearance") + FONTS, ready=press("Element outline"), step=key(19, f"{kept}?.elementOutline"), steps=20, gap=400),
 "composer outline key, 3 fonts": dict(route="/settings", init=tab("appearance") + FONTS, ready=press("Composer outline"), step=key(19, f"{kept}?.composerOutline"), steps=20, gap=400),
 "pointer switch, 3 fonts": dict(route="/settings", init=tab("appearance") + FONTS, ready=sw, step=lambda p, i: p.s.click(), steps=10, gap=400),
 "font menu, 600 fonts": dict(route="/settings", init=tab("appearance") + DEVICE, ready=fontready, step=fontmenu, steps=4, gap=300),
 "font menu keys, 600 fonts": dict(route="/settings", init=tab("appearance") + DEVICE, ready=fontready, step=fontkeys, steps=7, gap=100),
 "chats, window hidden": dict(route="/library?show=chats&chatView=chats", routes=chats, ready=chatready, step=chatsaway, steps=1, gap=100),
 "library tabs": dict(route="/library?show=suggested", ready=tabready, step=tabs, steps=8, gap=700, **LIB),
 "library select, images grid": dict(route="/library?show=images", ready=ticked, step=ticks, steps=10, gap=300, **LIB),
 "library select, images list": dict(route="/library?show=images", init=LIST, ready=ticked, step=ticks, steps=10, gap=300, **LIB),
 "library select, favorites grid": dict(route="/library?show=favorites", ready=ticked, step=ticks, steps=10, gap=300, **LIB),
 "library delete 125": dict(route="/library?folder=f0", ready=allof, step=remove, steps=2, gap=500, **LIB),
 "library delete 2500": dict(route="/library?show=images", init=LIST, ready=allof, step=remove, steps=2, gap=500, after=20000, **LIB),
 "library move 2500": dict(route="/library?show=images", init=LIST, ready=allof, step=move, steps=3, gap=500, after=20000, **LIB),
 "debug log": dict(route="/settings", init=tab("debugging") + "localStorage.setItem('unsloth_debug_log_refresh_mode', 'live');", routes=log, ready=logs, step=lambda p, i: i == 4 and logs(p), steps=5, gap=2000),
 "archived images": dict(route="/settings", init=tab("data"), routes=shelf, ready=openshelf, step=shelfopen, steps=1),
}
