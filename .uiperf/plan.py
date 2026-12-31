import json, time
JOBS = [dict(id=f"job{i}", status="done", position=None, place=None, prompt=f"a green fox number {i} in the snow, soft light", width=1024, height=1024, steps=20, seed=i, batch_size=1, workflow="create", loras=[], created_at=1767000000 + i, started_at=1767000001 + i, finished_at=1767000030 + i, error=None, image_ids=[f"x{i}"], seed_used=i) for i in range(5)]
queue = lambda p: p.route("**/api/inference/images/queue", lambda r: r.fulfill(json={"jobs": JOBS}) if r.request.method == "GET" else r.fallback())
def many(p):
    def h(r):
        if r.request.method != "GET": return r.fallback()
        d = r.fetch(headers={k: v for k, v in r.request.headers.items() if k != "if-none-match"}).json(); own = [x for x in d["items"] if x["id"].startswith("image:")]
        for i in range(2000 if own else 0): x = json.loads(json.dumps(own[i % len(own)])); x["id"] = f"image:copy{i}"; x["createdAt"] = x["updatedAt"] = 1700000000 + i; d["items"].append(x)
        r.fulfill(json=d)
    p.route("**/api/library", h)
PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
def running(p):
    n = [0]
    def h(r): n[0] += 1; s = min(400, n[0] // 4); r.fulfill(json=dict(active=True, step=s, total_steps=400, fraction=s / 400, eta_seconds=60, phase="denoise", preview=PNG, preview_seq=s))
    p.route("**/api/inference/images/generate-progress*", h)
box = lambda p: p.locator("main textarea:visible").first.click()
key = lambda t: (lambda p, i: p.keyboard.type(t[i % len(t)]))
def tool(p):
    p.locator("[data-tour=images-tools] button:visible").nth(1).click(); p.wait_for_timeout(1500); print("   strip tiles", p.locator("[role=toolbar][aria-label=Pictures] button").count(), "live", p.get_by_test_id("images-strip-live-preview").count()); b = p.locator("main textarea:visible").first; b.count() and b.click()
def opened(p):
    if p.get_by_test_id("create-panel").evaluate("e => e.hidden"): p.locator("[data-settings-button]:visible").first.click(); p.wait_for_timeout(600)
    print("   panel hidden", p.get_by_test_id("create-panel").evaluate("e => e.hidden")); box(p)
def size(p):
    if not p.get_by_label("Picture size").count(): p.locator("main button[aria-haspopup]:visible").first.click(); p.wait_for_timeout(500)
    for b in p.locator("main button[aria-haspopup]:visible").all():
        if p.get_by_role("slider", name="Picture size").count(): break
        p.keyboard.press("Escape"); b.click(); p.wait_for_timeout(400)
    s = p.get_by_role("slider", name="Picture size"); print("   size slider", s.count(), "pictures", p.locator("main img:visible").count()); s.first.focus()
T = "a green fox runs over the hill "
PLAN = {
 "typing, panel closed": dict(route="/images", ready=lambda p: (print("   panel hidden", p.get_by_test_id("create-panel").evaluate("e => e.hidden")), box(p)), step=key(T), steps=30, gap=150),
 "typing, panel open": dict(route="/images", ready=opened, step=key(T), steps=30, gap=150),
 "video typing, panel closed": dict(route="/video", ready=box, step=key(T), steps=30, gap=150),
 "at rest, 5 finished queue jobs": dict(route="/images", routes=queue, step=lambda p, i: None, steps=4, gap=5000),
 "typing during a run, tool open": dict(route="/images", routes=running, ready=tool, step=key(T), steps=20, gap=150),
 "picture size, 2060 pictures": dict(route="/images", routes=many, ready=size, step=lambda p, i: p.keyboard.press("ArrowRight" if i < 20 else "ArrowLeft"), steps=40, gap=60),
}
