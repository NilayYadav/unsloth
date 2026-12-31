import threading, time
REPOS = [dict(repo_id=f"{('unsloth', 'city96', 'someone')[i % 3]}/FLUX-{i:03d}-GGUF", size_bytes=6 * 2**30 + i, last_modified=1767000000 - i * 100, pipeline_tag="text-to-image", task="text-to-image", partial=False, cache_path=f"/x/{i}", model_format="gguf") for i in range(300)]
def routes(p):
    p.route("**/api/hub/cached-gguf*", lambda r: r.fulfill(json=dict(cached=REPOS)))
    def variants(r):
        n = r.request.url.split("repo_id=")[1].split("&")[0].replace("%2F", "/"); p.asked = getattr(p, "asked", 0) + 1
        r.fulfill(json=dict(repo_id=n, variants=[dict(filename="flux-Q4_K_M.gguf", quant="Q4_K_M", size_bytes=6 * 2**30, downloaded=True)], has_vision=False, default_variant="Q4_K_M", dependencies_resolved=True, extras_pending=False, resolved_locally=False))
    p.route("**/api/hub/gguf-variants?*", variants)
def ready(p):
    p.locator("[data-tour=images-model]:visible").first.click(); p.wait_for_timeout(2500); print("   tabs", p.get_by_role("tab", name="On Device").count(), "asked before", getattr(p, "asked", 0))
def step(p, i):
    p.get_by_role("tab", name="On Device").first.click()
    for _ in range(100):
        p.wait_for_timeout(200)
        if getattr(p, "asked", 0) >= 300: break
    p.wait_for_timeout(1500); print("   asked", getattr(p, "asked", 0), "rows", p.locator("[data-model-picker-option]").count(), "quant labels", p.get_by_text("Q4_K_M").count())
PLAN = {"On Device opens, 300 GGUF repos": dict(route="/images", routes=routes, init="localStorage.setItem('unsloth_model_selector_section', 'recommended')", ready=ready, step=step, steps=1, gap=500)}
