"""idle.py MODE(count|time) ROUNDS: idle server and page, base against fix. SRC_x and DIST_x in the environment."""
import collections, json, os, random, re, runpy, statistics as st, struct, subprocess, sys, time, urllib.request
from pathlib import Path
H = Path(__file__).parent; mode, rounds = sys.argv[1], int(sys.argv[2]); T = (H / "sweep.py").read_text(); R = collections.defaultdict(lambda: collections.defaultdict(list)); random.seed(5)
SETUP = T[T.index("import argparse"):T.index("rows = []\n")].replace("Path(__file__)", f"Path({str(H / 'sweep.py')!r})")
LOGIN = "\n".join(l[4:] for l in T[T.index("    for _ in range(900):"):T.index("    with sync_playwright()")].splitlines())
VIS = "(() => { window.__hid = false; Object.defineProperty(Document.prototype, 'hidden', { configurable: true, get: () => window.__hid }); Object.defineProperty(Document.prototype, 'visibilityState', { configurable: true, get: () => window.__hid ? 'hidden' : 'visible' }); window.__hide = (v) => { window.__hid = v; document.dispatchEvent(new Event('visibilitychange')); }; window.__toast = 0; new MutationObserver(() => { if (!window.__toast && document.body && /Preparing FLUX/.test(document.body.innerText)) window.__toast = Date.now() / 1000; }).observe(document, { subtree: true, childList: true, characterData: true }); })()"
S1 = 120
for rnd in range(rounds):
    for arm in (("base", "fix") if rnd % 2 == 0 else ("fix", "base")):
        work = H / f"w_{arm}"; work.mkdir(exist_ok=True); cnt = work / "count.bin"; cnt.write_bytes(b"\0" * 64)
        for s in (".rows", ".train", ".train.at"): Path(str(cnt) + s).unlink(missing_ok=True)
        os.environ.update(EXTRA_PATH=str(H / "hook"), IDLE_COUNT=str(cnt)); mode == "count" and os.environ.update(IDLE_TRACE="1")
        sys.argv = ["sweep.py", "--src", os.environ["SRC_" + arm], "--dist", os.environ["DIST_" + arm], "--work", str(work), "--out", str(work / "x.json"), "--python", sys.executable]
        exec(SETUP)
        try:
            exec(LOGIN)
            def procs(): p = psutil.Process(srv.pid); return [p, *p.children(recursive=True)]
            def cpu(): return sum(sum(p.cpu_times()[:2]) for p in procs() if p.is_running())
            def counts(): return struct.unpack("<3q", cnt.read_bytes()[:24])
            def span(label, secs, page=None, reqs=None, size=None):
                M = (lambda: next(x["value"] for x in cdp.send("Performance.getMetrics")["metrics"] if x["name"] == "TaskDuration")) if page else (lambda: 0)
                reqs is not None and (reqs.clear(), size.clear()); a, c, m = cpu(), counts(), M(); t = time.time()
                page.wait_for_timeout(secs * 1000) if page else time.sleep(secs)
                d = (time.time() - t) / 60; row = dict(server_cpu_ms=1000 * (cpu() - a) / d, page_cpu_ms=1000 * (M() - m) / d, opens=(counts()[0] - c[0]) / d, locks=(counts()[1] - c[1]) / d, statements=(counts()[2] - c[2]) / d)
                if reqs is not None: row.update(requests=sum(reqs.values()) / d, kb=sum(size.values()) / 1024 / d); print("  ", label, arm, {k: round(v / d, 1) for k, v in reqs.most_common(12)}, "| KB", {k: round(v / 1024 / d, 1) for k, v in size.most_common(4)}, flush=True)
                for k, v in row.items(): R[label][k, arm].append(v)
                print(f"{label:28} {arm:5}", {k: round(v, 1) for k, v in row.items()}, flush=True)
            time.sleep(75); span("server alone", S1)
            with sync_playwright() as pw:
                br = pw.chromium.launch(headless=True)
                def opened(extra, route="/chat"):
                    global cdp
                    ctx = br.new_context(viewport={"width": 1440, "height": 900}); ctx.add_init_script(VIS); ctx.add_init_script("(() => { const s = %s; for (const k in s) localStorage.setItem(k, s[k]); })()" % json.dumps({**LS, **extra})); page = ctx.new_page(); reqs, size, ids = collections.Counter(), collections.Counter(), {}
                    page.on("pageerror", lambda e: print("!! page error", arm, str(e)[:200], flush=True)); cdp = ctx.new_cdp_session(page); cdp.send("Performance.enable", {"timeDomain": "threadTicks"}); cdp.send("Network.enable")
                    def sent(e):
                        u = e["request"]["url"]
                        if "/api/" in u: n = re.sub(r"\?.*", "", u.split("/api/")[1]); ids[e["requestId"]] = n; reqs[n] += 1
                    cdp.on("Network.requestWillBeSent", sent); cdp.on("Network.loadingFinished", lambda e: ids.get(e["requestId"]) and size.update({ids[e["requestId"]]: int(e["encodedDataLength"])})); page.goto(base + route, wait_until="load"); page.wait_for_timeout(25000); return ctx, page, reqs, size
                ctx, page, reqs, size = opened({}); span("page visible", S1, page, reqs, size); rnd == 0 and page.screenshot(path=f"out/{mode}_{arm}.png", animations="disabled")
                page.evaluate("__hide(true)"); page.wait_for_timeout(12000); span("page hidden", 60, page, reqs, size); page.evaluate("__hide(false)"); page.wait_for_timeout(8000)
                waits = []
                for i in range(12 if mode == "time" else 3):  # a run started elsewhere: when does the notice come?
                    page.wait_for_timeout(9000 + random.random() * 4000); page.evaluate("window.__toast = 0"); f = Path(str(cnt) + ".train"); f.write_text("1")
                    for _ in range(100):
                        page.wait_for_timeout(100)
                        if page.evaluate("window.__toast"): break
                    waits.append(round(page.evaluate("window.__toast") - float(Path(str(f) + ".at").read_text()), 2)); f.unlink(); page.wait_for_timeout(500)
                R["notice of a run elsewhere, s"]["s", arm] += waits; print("notice after s", arm, waits, flush=True); ctx.close()
                Path(str(cnt) + ".rows").write_text("1"); time.sleep(1)
                ctx, page, reqs, size = opened({"unsloth_show_loaded_models_indicator": "true"}); span("50 calls listed, models card", S1, page, reqs, size); rnd == 0 and page.screenshot(path=f"out/{mode}_{arm}_card.png", animations="disabled"); ctx.close(); br.close()
            def ms(path, n=40):
                q = urllib.request.Request(base + path, headers={"Authorization": f"Bearer {tok['access_token']}"}); v = []; a = cpu()
                for _ in range(n): t = time.perf_counter(); b = urllib.request.urlopen(q, timeout=60).read(); v.append(1000 * (time.perf_counter() - t))
                return f"{st.median(v):6.1f} ms, server CPU {1000 * (cpu() - a) / n:5.1f} ms, {len(b)} bytes", b
            for p in ("/api/inference/audio/stt/status?check_transformers=false", "/api/inference/audio/stt/status?check_transformers=false&resident_only=true", "/api/inference/monitor", "/api/hub/active-downloads", "/api/chat/revision", "/api/chat/revision?training=true"): print(f"route {arm:5} {p:80}", ms(p)[0], flush=True)
            if arm == "fix":
                b = json.loads(ms("/api/inference/monitor?known=", 1)[1]); print(f"route fix   monitor, entries known {'':46}", ms("/api/inference/monitor?known=" + b["entries_token"])[0], "rows", len(b["entries"]), flush=True)
        finally: srv.terminate(); srv.wait(30)
print("\n== median (min-max) per minute")
for label, d in R.items():
    for k in dict.fromkeys(k for k, _ in d):
        f = lambda v: f"{st.median(v):8.1f} ({min(v):.1f}-{max(v):.1f})"; print(f"{label:30} {k:14} base {f(d[k, 'base'])}  fix {f(d[k, 'fix'])}", flush=True)
