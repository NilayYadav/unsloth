"""What a long agent reply costs per streamed piece, two builds in turn: the repo's own page with fake API (tests/studio/_area_matrix.py), fake tool calls and reasoning.
Same arguments as act_time.py, so temp/act_staging.sh runs it: SCRIPT=scripts/perf/reply_cost.py bash temp/act_staging.sh NAME WORKTREE any_plan.py 5
Each scene: a start sent at once, then a tail of pieces at --ms; CPU of the main thread is counted over the tail only. --count: one round, and the finished replies of both sides compared (text and HTML without ids)."""
import argparse, collections, hashlib, json, re, statistics as st, sys
from pathlib import Path
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--src", required=True); A("--dists", required=True); A("--work", default=""); A("--python", default=""); A("--plan", default=""); A("--rounds", type=int, default=3); A("--only", default=""); A("--count", action="store_true"); A("--profile", action="store_true"); A("--trace", action="store_true"); A("--shots", default=""); A("--ms", type=int, default=30); z = ap.parse_args()
sys.path.insert(0, z.src + "/tests/studio")
import _area_matrix as am
from playwright.sync_api import sync_playwright
P = "The scheduler drains each buffer before the next commit, so the observer sees **one state** and `flush()` returns early. "
def d(x): return {"id": "gate", "object": "chat.completion.chunk", "created": 0, "model": am.STUB_MODEL, "choices": [{"index": 0, "delta": x, "finish_reason": None}]}
def call(i, name, args, result): return [{"type": "tool_start", "tool_name": name, "tool_call_id": f"c{i}", "arguments": args}, {"type": "tool_end", "tool_name": name, "tool_call_id": f"c{i}", "result": result}]
words = [" ".join((P * 40).split(" ")[i:i + 3]) + " " for i in range(0, 900, 3)]
tail = [d({"content": w + ("\n\n" if i % 30 == 29 else "")}) for i, w in enumerate(words)]
def agent(n):
    out = []
    for i in range(n): out += [d({"reasoning_content": f"Step {i}: check the buffer. "}), d({"content": f"\n\n**Round {i}.** {P}\n\n"}), *call(2 * i, "python", {"code": f"print({i})\nx = {i} * 2"}, f"{i}\nok"), *call(2 * i + 1, "terminal", {"command": f"ls dir{i}"}, f"a{i}.txt\nb{i}.txt")]
    return out
def plots(n, kb):
    out = []
    for i in range(n): out += [d({"content": f"\n\nPlot {i}: {P}\n\n"}), *call(i, "python", {"code": f"plot({i})"}, f"done {i}\n__IMAGES__:" + json.dumps([f"plot_{i}.png", f"map_{i}.png"]))]
    for i in range(n): out += [d({"content": f"\n\n## Part {i}\n\n" + "".join(f"{P}\n\n" for _ in range(kb * 1024 // n // len(P)))}), *call(500 + i, "web_search", {"query": f"q{i}"}, P)]
    return out
SCENES = {"agent reply, 150 rounds of 2 tools": agent(150), "agent reply, 40 rounds of 2 tools": agent(40), "20 plots, then 100 KB of text": plots(20, 100), "plain reply of 100 KB": [d({"content": "".join(f"{P}\n\n" if i % 4 == 3 else P for i in range(100 * 1024 // len(P)))})], "short reply": [d({"content": P})]}
SHIM = """(([heads, tail, ms]) => { const real = window.fetch.bind(window); window.fetch = (input, init) => { const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url; if (!/\\/v1\\/chat\\/completions(\\?|$)/.test(url)) return real(input, init);
  window.__phase = 'head'; const enc = new TextEncoder(), line = (f) => enc.encode('data: ' + JSON.stringify(f) + '\\n\\n'); let i = -1; const head = heads;
  const body = new ReadableStream({ pull: (c) => new Promise((ok) => { if (i < 0) { i = 0; let k = 0; const more = () => { for (let n = 0; n < 12 && k < head.length; n++) c.enqueue(line(head[k++])); if (k < head.length) setTimeout(more, 20); else setTimeout(() => { window.__phase = 'ready'; const go = () => window.__go ? (window.__phase = 'tail', ok()) : setTimeout(go, 20); go(); }, 2500); }; more(); return; }
    setTimeout(() => { if (i < tail.length) c.enqueue(line(tail[i++])); else { c.enqueue(enc.encode('data: [DONE]\\n\\n')); c.close(); window.__phase = 'done'; } ok(); }, ms); }) });
  return Promise.resolve(new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } })); }; })"""
def traced(ev, label, name, n):
    main = {(e["pid"], e["tid"]) for e in ev if e.get("ph") == "M" and e.get("name") == "thread_name" and e["args"].get("name") == "CrRendererMain"}; xs = sorted((e for e in ev if e.get("ph") == "X" and (e["pid"], e["tid"]) in main), key=lambda e: (e["pid"], e["ts"], -e.get("dur", 0))); own = collections.Counter(); cnt = collections.Counter(); who = collections.defaultdict(lambda: [0, 0.0, 0]); stack = []
    for e in xs:
        while stack and (stack[-1]["pid"] != e["pid"] or stack[-1]["ts"] + stack[-1].get("dur", 0) <= e["ts"]): stack.pop()
        d = e.get("tdur", e.get("dur", 0)) / 1000; own[e["name"]] += d; cnt[e["name"]] += 1
        if stack: own[stack[-1]["name"]] -= d
        stack.append(e)
        if e["name"] in ("Layout", "UpdateLayoutTree"):
            g = e.get("args", {}); f = (g.get("beginData") or {}).get("stackTrace") or []; k = "(frame)" if not f else " < ".join(f"{x['functionName'] or '?'} {re.sub('-[^-]*$', '', x['url'].rsplit('/', 1)[-1])}:{x['lineNumber']}" for x in f[:3]); w = who[(e["name"][:6], k)]; w[0] += 1; w[1] += d; w[2] += g.get("elementCount", 0) or (g.get("beginData") or {}).get("dirtyObjects", 0)
    print(f"\n== {label} | {name} | own main thread ms per step, count per step"); [print(f"{v / n:8.1f} {cnt[k] / n:8.1f}  {k}") for k, v in own.most_common(18)]
    print(f"== {label} | {name} | layouts and restyles by caller: ms, count, elements per step"); [print(f"{w[1] / n:8.1f} {w[0] / n:7.1f} {w[2] / n:8.0f}  {k[0]} {k[1][:230]}") for k, w in sorted(who.items(), key=lambda q: -q[1][1])[:22]]
STOP = [{"id": "gate", "object": "chat.completion.chunk", "created": 0, "model": am.STUB_MODEL, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
HTML = r"""() => { const a = [...document.querySelectorAll('[data-role="assistant"]')].pop(); const c = a.cloneNode(true); for (const e of [c, ...c.querySelectorAll('*')]) for (const x of [...e.attributes]) if (/^(id|style|for|aria-controls|aria-labelledby|aria-describedby|data-message-id)$/.test(x.name)) e.removeAttribute(x.name);
  return [c.outerHTML.replace(/\b\d+(\.\d+)?\s?(ms|s|m|tok\/s)\b/g, '#').replace(/[:«]r[0-9a-z]+[:»]/g, 'ID').replace(/[0-9a-f]{8}-[0-9a-f-]{20,}/g, 'ID').replace(/\d{1,2}:\d{2}(:\d{2})?\s?[AP]M/g, 'TIME'), a.textContent.length, a.querySelectorAll('[data-slot*="tool"]').length]; }"""
arms = [a.split("=", 1) for a in z.dists.split(",")]; R = collections.defaultdict(lambda: collections.defaultdict(list)); page_html = collections.defaultdict(dict); rounds = 1 if z.count else z.rounds
with sync_playwright() as pw:
    br = pw.chromium.launch(headless=True); srv = {n: am.serve_app(Path(p)) for n, p in arms}
    for rnd in range(rounds):
        for name, _ in (arms if rnd % 2 == 0 else arms[::-1]):
            for label, head in SCENES.items():
                if not re.search(z.only, label): continue
                am.STREAM_SHIM = SHIM; am.stream_frames = lambda h=head: h
                am.STREAM_MS = z.ms; dump = json.dumps
                try:
                    am.json = type("J", (), {**{k: getattr(json, k) for k in ("loads", "dump", "load", "JSONDecodeError")}, "dumps": staticmethod(lambda o, *a, **k: dump([o[0], tail + STOP, z.ms] if isinstance(o, list) and len(o) == 2 and o[1] == z.ms else o, *a, **k))})
                    pg = am.Page(br, srv[name][1], 3, am.app_modes()[0], am.settings_tabs()); page = pg.page; page.set_default_timeout(90000)
                    page.locator("form textarea").first.click(); page.keyboard.type("Go on, please."); page.keyboard.press("Enter")
                    page.wait_for_function("window.__phase === 'ready'", timeout=240000); page.wait_for_timeout(1500); c = pg.ctx.new_cdp_session(page); c.send("Performance.enable", {"timeDomain": "threadTicks"}); M = lambda: {x["name"]: x["value"] for x in c.send("Performance.getMetrics")["metrics"]}
                    prof = z.profile and rnd == 0
                    tr = z.trace and rnd == 0; tr and br.start_tracing(page=page, categories=["devtools.timeline", "blink", "cc", "v8", "disabled-by-default-devtools.timeline", "disabled-by-default-devtools.timeline.stack"])
                    if prof: c.send("Profiler.enable"); c.send("Profiler.setSamplingInterval", {"interval": 200}); c.send("Profiler.start")
                    a = M(); page.evaluate("window.__go = true"); page.wait_for_function("window.__phase === 'done'", timeout=240000); b = M(); k = len(tail); tr and traced(json.loads(br.stop_tracing())['traceEvents'], label, name, k); g = lambda *n: 1000 * sum(b.get(x, 0) - a.get(x, 0) for x in n) / k
                    R[label][name].append((g("TaskDuration"), g("ScriptDuration"), g("RecalcStyleDuration", "LayoutDuration")))
                    if prof:
                        X = c.send("Profiler.stop")["profile"]; own = collections.Counter(); by = {x["id"]: x["callFrame"] for x in X["nodes"]}
                        for s, t in zip(X["samples"], X["timeDeltas"]): f = by[s]; own[f"{f['functionName'] or '(anonymous)'} {f['url'].rsplit('/', 1)[-1]}:{f['lineNumber'] + 1}"] += t / 1000
                        print(f"\n== {label} | {name} | own time in ms, whole tail"); [print(f"{v:8.1f}  {q}") for q, v in own.most_common(18)]
                    if rnd == 0:
                        page.wait_for_function("!document.querySelector('.aui-composer-cancel')"); page.wait_for_timeout(3000); h, n, tools = page.evaluate(HTML); page_html[label][name] = h; print(f"   {label} | {name} | reply {n} letters, {tools} tool elements, HTML {len(h)} {hashlib.sha1(h.encode()).hexdigest()[:10]} | page errors {pg.errors[:2]}", flush=True)
                        if z.shots: Path(z.shots).mkdir(parents=True, exist_ok=True); page.screenshot(path=f"{z.shots}/{re.sub('[^a-z0-9]+', '_', label.lower())}_{name}.png", animations="disabled")
                    pg.close()
                except Exception as e: print(f"!! {label} | {name}: {str(e)[:500]}", flush=True)
                finally: am.json = json
    br.close()
f = lambda v, n: f"{st.median(x[n] for x in v):7.2f} ({min(x[n] for x in v):.2f}-{max(x[n] for x in v):.2f})"
for l, by in R.items():
    for n, _ in arms:
        if by[n]: print(f"{l:36} | {n:5} | main {f(by[n], 0)} | script {f(by[n], 1)} | style+layout {f(by[n], 2)} ms per piece", flush=True)
    H = page_html[l]
    if len(H) == 2: print(f"{l:36} | draws per step: finished reply {'THE SAME' if len(set(H.values())) == 1 else '!! DIFFERENT'} on both sides", flush=True)
