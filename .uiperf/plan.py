import json, math, re, time
from datetime import datetime, timezone, timedelta
from urllib.parse import urlparse, parse_qs
JOB = "job-live-1"
loss = lambda i: round(2.5 / (1 + i / 8000) + 0.12 * math.sin(i * 1.7) + 0.05 * math.sin(i * 0.013), 6)
lr = lambda i: round(2e-4 * max(0.0, 1 - i / 100000), 10)
gn = lambda i: round(0.8 + 0.3 * math.sin(i * 0.9), 5)
INIT = """(() => { const f = window.fetch, enc = new TextEncoder(); window.__sse = [0, 0];
window.fetch = async (u, o) => { const url = typeof u === 'string' ? u : (u.url || String(u));
 if (!/\\/api\\/train\\/progress|\\/jobs\\/[^/]+\\/events/.test(url)) return f(u, o);
 const r = await f(u, o); if (!r.ok) return r; const t = await r.text(); window.__sse[0]++; window.__sse[1] += t.length; let ctl;
 const s = new ReadableStream({ start(c) { ctl = c; if (t) c.enqueue(enc.encode(t)); } });
 window.__push = (x) => ctl.enqueue(enc.encode(x));
 o?.signal?.addEventListener('abort', () => { try { ctl.error(new DOMException('gone', 'AbortError')); } catch {} });
 return new Response(s, { status: 200, headers: { 'content-type': 'text/event-stream' } }); }; })()"""
def event(i, total):
    return f"id: {i}\nevent: progress\ndata: " + json.dumps(dict(job_id=JOB, step=i, total_steps=total, loss=loss(i), learning_rate=lr(i), progress_percent=100 * i / total, epoch=i / total * 3, elapsed_seconds=1000 + i * 0.05, eta_seconds=(total - i) * 0.05, session_start_step=0, grad_norm=gn(i), num_tokens=i * 512, eval_loss=None, memory_peaks=None, rl_metrics=None)) + "\n\n"
S = {}
def world(p, n=50000, running=True, runs=30, messages=False, offload=0, other_running=False):
    S.clear(); S.update(n=n, running=running, log={}, msg="Training in progress", total=100000, polls=0, runs=runs)
    def note(k, body): e = S["log"].setdefault(k, [0, 0]); e[0] += 1; e[1] += len(body)
    def out(r, k, d): b = json.dumps(d, separators=(",", ":")); note(k, b); r.fulfill(body=b, content_type="application/json")
    def status(r):
        q = parse_qs(urlparse(r.request.url).query); lo = int(q["history_from"][0]) if q.get("history_job_id") == [JOB] and "history_from" in q else 1; n = S["n"]; st = list(range(lo, n + 1)); S["polls"] += 1; run = S["running"]
        if messages: S["msg"] = f"Evaluating... {S['polls'] * 10} batches"
        out(r, "status" + ("" if lo > 1 else " (all)"), dict(job_id=JOB, start_request_id=None, start_request_state=None, phase="training" if run else "completed", is_training_running=run, eval_enabled=False, message=S["msg"], error=None, warnings=[], details=dict(epoch=1.5, step=n, total_steps=S["total"], loss=loss(n), learning_rate=lr(n), elapsed_seconds=2500, eta_seconds=2500, output_dir="/tmp/out", drafter=None, model_download_repo_id=None), parallel=None, metric_history=dict(steps=st, loss=[loss(i) for i in st], lr=[lr(i) for i in st], grad_norm=[gn(i) for i in st], grad_norm_steps=st, eval_loss=[], eval_steps=[], rl=[]), memory_peaks=None))
    def metrics(r):
        q = parse_qs(urlparse(r.request.url).query); lo = int(q["history_from"][0]) if "history_from" in q else 1; n = S["n"]; st = list(range(lo, n + 1))
        out(r, "metrics" + ("" if lo > 1 else " (all)"), dict(job_id=JOB, loss_history=[loss(i) for i in st], lr_history=[lr(i) for i in st], step_history=st, grad_norm_history=[gn(i) for i in st], grad_norm_step_history=st, current_loss=loss(n), current_lr=lr(n), current_step=n))
    def progress(r):
        L = r.request.headers.get("last-event-id"); b = ""
        if S["running"]: b = event(S["n"], S["total"]) if L is None else "".join(event(i, S["total"]) for i in range(int(L) + 1, S["n"] + 1))
        note("progress", b); r.fulfill(body="retry: 3000\n\n" + b, content_type="text/event-stream")
    t0 = datetime.now(timezone.utc)
    def run(i):
        live = i == 0 and (running or other_running); s = "running" if live else ["completed", "stopped", "error"][i % 3]
        return dict(id=JOB if i == 0 else f"run-{i}", status=s, model_name=f"unsloth/model-{i % 5}", project_name=f"project {i % 4}", dataset_name=f"org/dataset-{i % 6}", display_name=f"Run number {i}", started_at=(t0 - timedelta(hours=i * 7 + 1)).isoformat(), ended_at=None if live else t0.isoformat(), total_steps=S["total"], final_step=S["n"] + (S["polls"] if live else 0) if i == 0 else 1000 + i, final_loss=loss(100 + i + (S["polls"] if live else 0)), output_dir=f"/tmp/out{i}", can_resume=s == "stopped", resume_blocked_reason=None, resumed_later=False, artifacts_available=True, has_preview_model=False, preview_ref=None, preview_sig=None, duration_seconds=None if live else 3600 + i, error_message=None, loss_sparkline=[round(2 / (1 + k / 9) + 0.1 * math.sin(k * i), 4) for k in range(50)])
    def runs_list(r):
        q = parse_qs(urlparse(r.request.url).query); lim = int(q["limit"][0]); off = int(q["offset"][0]); S["polls"] += 1
        if lim > 200: note("runs 422", ""); return r.fulfill(status=422, json={"detail": "limit"})
        out(r, "runs", dict(runs=[run(i) for i in range(off, min(S["runs"], off + lim))], total=S["runs"]))
    cfg = dict(model_name="unsloth/model-0", training_type="LoRA/QLoRA", load_in_4bit=True, max_steps=100000, learning_rate=2e-4, batch_size=2, hf_dataset="org/dataset-0")
    def detail(r):
        u = urlparse(r.request.url); i = 0 if u.path.endswith(JOB) else int(u.path.rsplit("-", 1)[1]); st = [] if "include_metrics=false" in u.query else list(range(1, 50001))
        out(r, "run detail", dict(run=run(i), config=cfg, metrics=dict(step_history=st, loss_history=[loss(k) for k in st], loss_step_history=st, lr_history=[lr(k) for k in st], lr_step_history=st, grad_norm_history=[gn(k) for k in st], grad_norm_step_history=st, eval_loss_history=[], eval_step_history=[], final_epoch=1.5 if st else None, final_num_tokens=None, rl_history=[])))
    p.route("**/api/train/status*", status); p.route("**/api/train/metrics*", metrics); p.route("**/api/train/progress*", progress); p.route(re.compile(r"/api/train/runs\?"), runs_list); p.route(re.compile(r"/api/train/runs/[^/?]+(\?.*)?$"), detail)
    if offload: p.route("**/api/train/offload", lambda r: r.fulfill(json=dict(active=True, total_layers=48, swapped=list(range(48 - offload, 48)), prefetch_depth=2, host_bytes=8 << 30, pinned_bytes=8 << 30, copies=100, copy_ms=900, stall_ms=10, compute_ms=900, layers=100, vram_allocated_bytes=9 << 30, vram_peak_bytes=11 << 30, vram_total_bytes=24 << 30, vram_fraction=1)))
def shown(p, tag="   "):
    print(tag, "charts", p.locator("main .recharts-surface:visible").count(), "line points", p.evaluate("[...document.querySelectorAll('main .recharts-line-curve')].map(e => (e.getAttribute('d') || '').split(/[LC]/).length)"), "tab", p.locator("main [role=tab][aria-selected=true]:visible").all_inner_texts(), "| wire", {k: tuple(v) for k, v in S["log"].items()}, "sse", p.evaluate("window.__sse"), flush=True)
def charts(p):
    p.locator("main .recharts-surface").first.wait_for(timeout=20000); p.locator("main .recharts-surface").first.scroll_into_view_if_needed(); p.wait_for_timeout(1000); shown(p); S["log"].clear(); p.evaluate("window.__sse = [0, 0]")
go = lambda p, u: p.evaluate("u => history.pushState({}, '', u)", u)
def back(missed, steps):
    def f(p, i):
        if i % 2 == 0: go(p, "/tasks"); S["n"] += missed
        else: go(p, "/studio"); p.wait_for_timeout(1500)
        if i == steps - 1: charts_end(p)
    return f
def charts_end(p):
    p.locator("main .recharts-surface").first.wait_for(timeout=20000); p.wait_for_timeout(1500); shown(p, "   end:"); print("    ", p.locator("main").first.inner_text().replace("\n", " ")[:420], flush=True)
def push(p, i):
    S["n"] += 1; p.evaluate("e => window.__push(e)", event(S["n"], S["total"]))
    if i == 19: p.wait_for_timeout(600); shown(p, "   end:")
def finished(p): p.get_by_role("tab", name="Current Run").first.click(); charts(p)
def slider(p):
    finished(p); p.get_by_label("Open chart settings").first.click(); p.wait_for_timeout(700)
    n = p.evaluate("""() => { const all = [...document.querySelectorAll('[role=slider]')]; const i = all.findIndex(s => { let e = s; for (let k = 0; k < 6 && e; k++) { e = e.parentElement; if (/^Smoothing/.test(e?.textContent || '')) return true; } return false; }); all[i]?.focus(); return [all.length, i, all[i]?.getAttribute('aria-valuenow')]; }"""); print("   sliders", n)
def slide(p, i):
    p.keyboard.press("ArrowRight" if i < 10 else "ArrowLeft")
    if i == 14: print("   slider now", p.evaluate("document.activeElement?.getAttribute('aria-valuenow')"))
def past(p):
    p.get_by_text("Run number 3", exact=True).first.click(); charts(p); print("   title", p.locator("main h1").first.inner_text())
def rest(n, tail):
    def f(p, i):
        if i == n - 1: p.wait_for_timeout(50); tail(p)
    return f
def cards(more):
    def f(p):
        p.get_by_role("tab", name="History").first.click(); p.wait_for_timeout(1200)
        for _ in range(more): p.get_by_role("button", name="Load more").click(); p.wait_for_timeout(500)
        print("   cards", p.locator("main button[aria-labelledby^=training-run-]").count(), "sparklines", p.locator("main svg[role=img]").count()); S["log"].clear()
    return f
def cards_end(p): print("   end: cards", p.locator("main button[aria-labelledby^=training-run-]").count(), "wire", dict(S["log"]), "first:", p.locator("main button[aria-labelledby^=training-run-]").first.inner_text().replace("\n", " ")[:160], flush=True)
RID = "11111111-2222-3333-4444-555555555555"
def recipe(p, lines=1500, moving=True):
    S.clear(); S.update(k=0, puts=0, polls=0); now = int(time.time() * 1000)
    line = lambda k: f"[{9 + k // 3600 % 3}:{k // 60 % 60:02d}:{k % 60:02d} AM] [INFO] {['Generating column answer for batch', 'Rate limited, waiting for the model', 'Record passed validation'][k % 3]} {k}"
    S["line"] = line
    ex = dict(id="ex-1", recipeId=RID, jobId="rj-1", kind="full", run_name="Long run", status="active", rows=5000, createdAt=now - 3600000, finishedAt=None, recipeSignature="x", stage="generating", current_column="answer", completed_columns=["question"], progress=dict(done=100, total=5000, percent=2, eta_sec=900, rate=5, ok=100, failed=0), column_progress=None, batch=dict(idx=1, total=5), source_progress=None, model_usage=None, lastEventId=lines, artifact_path=None, log_lines=[line(k) for k in range(lines)], dataset=[], datasetTotal=0, datasetPage=1, datasetPageSize=20, analysis=None, processor_artifacts=None, error=None)
    def st(r): S["polls"] += 1; r.fulfill(json=dict(job_id="rj-1", status="active", stage="generating", current_column="answer", completed_columns=["question"], batch=dict(idx=1, total=5), progress=dict(done=100 + (S["polls"] if moving else 0), total=5000, percent=2, eta_sec=900, rate=5, ok=100, failed=0), column_progress=None, source_progress=None, model_usage=None, rows=5000, cols=3, error=None, artifact_path=None))
    def exs(r):
        if r.request.method == "GET": return r.fulfill(json=dict(executions=[ex]))
        S["puts"] += 1; r.fulfill(json=dict(ok=True))
    p.route(re.compile(rf"/api/data-recipe/recipes/{RID}(\?.*)?$"), lambda r: r.fulfill(json=dict(id=RID, name="Speed recipe", payload=dict(recipe=dict(columns=[]), run=dict(rows=5), ui=dict(nodes=[], edges=[])), createdAt=now, updatedAt=now)))
    p.route(re.compile(rf"/api/data-recipe/recipes/{RID}/executions"), exs); p.route(re.compile(r"/api/data-recipe/jobs/rj-1/status"), st); p.route(re.compile(r"/api/data-recipe/jobs/rj-1/dataset"), lambda r: r.fulfill(status=404, json=dict(detail="dataset not ready"))); p.route(re.compile(r"/api/data-recipe/jobs/rj-1/events"), lambda r: r.fulfill(body=": hi\n\n", content_type="text/event-stream"))
TERM = "main .font-mono.overflow-auto"
def term(p): t = p.locator(TERM).last; return t.evaluate("e => ({lines: e.querySelectorAll('p').length, first: e.querySelector('p')?.textContent, last: [...e.querySelectorAll('p')].at(-1)?.textContent, top: Math.round(e.scrollTop), height: e.scrollHeight, view: e.clientHeight, kept: window.__first ? [...e.querySelectorAll('p')].filter(x => x.__k).length : null})")
def overview(up=False):
    def f(p):
        p.get_by_role("tab", name="Overview").click(); p.wait_for_timeout(800); t = p.locator(TERM).last; t.scroll_into_view_if_needed()
        t.evaluate("(e, up) => { e.scrollTop = up ? 6000 : e.scrollHeight }", up); p.wait_for_timeout(200)
        t.evaluate("e => { window.__first = 1; e.querySelectorAll('p').forEach(x => x.__k = 1) }"); print("   terminal", term(p))
    return f
def logline(n):
    def f(p, i):
        k = 1500 + i if S.get("full", True) else i; p.evaluate("e => window.__push(e)", f"id: {k + 1}\nevent: log\ndata: " + json.dumps(dict(type="log", level="info", message=S["line"](k), ts=1767000000 + k)) + "\n\n")
        if i == n - 1: p.wait_for_timeout(400); print("   end:", term(p), "puts", S["puts"], "polls", S["polls"], flush=True)
    return f
VIEW = INIT + f"; localStorage.setItem('recipe-studio:view-mode:{RID}', 'executions')"
PLAN = {
 "load, live run 50k": dict(route="/studio", init=INIT, routes=lambda p: (world(p), p.on("close", lambda _: print("   wire at load", {k: tuple(v) for k, v in S["log"].items()}))), load=True, wait=9000),
 "back to the run, nothing missed": dict(route="/studio", init=INIT, routes=lambda p: world(p, n=50000), ready=charts, step=back(0, 8), steps=8, gap=1500),
 "back to the run, 5000 missed": dict(route="/studio", init=INIT, routes=lambda p: world(p, n=20000), ready=charts, step=back(5000, 8), steps=8, gap=1500),
 "live run 50k, new steps": dict(route="/studio", init=INIT, routes=world, ready=charts, step=push, steps=20, gap=500),
 "smoothing slider, 50k": dict(route="/studio", init=INIT, routes=lambda p: world(p, running=False), ready=slider, step=slide, steps=20, gap=200),
 "finished run at rest": dict(route="/studio", init=INIT, routes=lambda p: world(p, n=3000, running=False), ready=finished, step=rest(6, lambda p: shown(p, "   end:")), steps=6, gap=5000),
 "past run, other run's message": dict(route="/studio", init=INIT, routes=lambda p: world(p, n=500, messages=True), ready=past, step=rest(6, lambda p: shown(p, "   end:")), steps=6, gap=3000),
 "history, 12 cards, one runs": dict(route="/studio", init=INIT, routes=lambda p: world(p, n=500), ready=cards(0), step=rest(5, cards_end), steps=5, gap=5000),
 "history, 60 cards, one runs": dict(route="/studio", init=INIT, routes=lambda p: world(p, n=500, runs=90), ready=cards(4), step=rest(5, cards_end), steps=5, gap=5000),
 "offload panel at rest": dict(route="/studio", init=INIT, routes=lambda p: world(p, n=500, offload=32), ready=lambda p: (charts(p), print("   layers", p.locator("main [role=img][title]").count()), p.locator("main [role=img][title]").first.scroll_into_view_if_needed()), step=rest(8, lambda p: print("   end: layers", p.locator("main [role=img][title]").count())), steps=8, gap=1000),
 "recipe log, 1500 lines": dict(route=f"/data-recipes/{RID}", init=VIEW, routes=recipe, ready=overview(), step=logline(40), steps=40, gap=250),
 "recipe log, scrolled up": dict(route=f"/data-recipes/{RID}", init=VIEW, routes=recipe, ready=overview(True), step=logline(20), steps=20, gap=250),
 "recipe run at rest": dict(route=f"/data-recipes/{RID}", init=VIEW, routes=lambda p: recipe(p, moving=False), ready=overview(), step=rest(6, lambda p: print("   end:", term(p), "puts", S["puts"], "polls", S["polls"])), steps=6, gap=1200),
}
