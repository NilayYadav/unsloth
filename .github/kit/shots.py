"""Images page with a slow fake engine: one numbered picture after the other. usage: shots.py URL HOME LABEL OUT"""

import json, os, re, sys, time, urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright

url, home, label, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
out.mkdir(parents = True, exist_ok = True)


def call(
    path,
    body = None,
    tok = None,
):
    h = {"Content-Type": "application/json", **({"Authorization": "Bearer " + tok} if tok else {})}
    return json.loads(
        urllib.request.urlopen(
            urllib.request.Request(
                url + path, None if body is None else json.dumps(body).encode(), h
            ),
            timeout = 120,
        ).read()
    )


boot = (home / "auth/.bootstrap_password").read_text().strip()
t = call("/api/auth/login", {"username": "unsloth", "password": boot})
t = call(
    "/api/auth/change-password",
    {"current_password": boot, "new_password": "Shots-" + os.urandom(9).hex()},
    t["access_token"],
)
tok = t["access_token"]
say = lambda *a: print("RESULT", label, *a, flush = True)
progress = lambda: call("/api/inference/images/generate-progress", tok = tok)
gallery = lambda: call("/api/inference/images/gallery?limit=50", tok = tok)["images"]


def until(
    f,
    limit = 90,
    every = 0.1,
):
    end = time.time() + limit
    while time.time() < end:
        if f():
            return True
        time.sleep(every)
    return False


seed_js = "(()=>{const s=%s;for(const k in s)localStorage.setItem(k,s[k]);})();" % json.dumps(
    {"unsloth_auth_token": tok, "unsloth_auth_refresh_token": t.get("refresh_token", "")}
)
bad = []
with sync_playwright() as p:
    b = p.chromium.launch()
    c = b.new_context(
        viewport = {"width": 1500, "height": 950},
        record_video_dir = str(out / "video"),
        record_video_size = {"width": 1500, "height": 950},
    )
    c.add_init_script(seed_js)
    pg = c.new_page()
    pg.on("pageerror", lambda e: say("page error", str(e)[:200]))
    tiles = pg.locator("[data-image-id]")

    def stage():
        i = pg.locator("img.media-stage-shadow")
        if not i.count():
            return None
        try:
            return i.first.evaluate(
                "e=>e.alt+'|'+e.src.slice(-8)+'|'+(e.complete&&e.naturalWidth)", timeout = 2000
            )
        except Exception:
            return None

    def ready():
        pg.goto(f"{url}/images", wait_until = "domcontentloaded")
        pg.wait_for_timeout(7000)
        if not pg.get_by_label("Batch size", exact = True).count():
            pg.locator("button[aria-expanded=false]").filter(
                has_text = re.compile("Advanced")
            ).first.click()
        pg.get_by_label("Batch size", exact = True).last.wait_for(timeout = 20000)

    def field(name, v):
        f = pg.get_by_label(name, exact = True).last
        f.fill(str(v))
        f.press("Enter")
        f.press("Tab")
        pg.wait_for_timeout(300)

    def start(
        prompt,
        seed,
        batch,
        runs = 1,
    ):
        field("Batch size", batch)
        field("Runs", runs)
        pg.locator("textarea").first.fill(prompt)
        pg.get_by_placeholder("Random if empty").fill(str(seed))
        pg.wait_for_timeout(300)
        pg.get_by_role("button", name = "Generate", exact = True).last.click()
        return time.time()

    try:
        ready()
        pg.screenshot(path = str(out / f"{label}_0_start.png"))
        t0 = start("Mountains at sunrise", 7, 4)
        assert until(lambda: progress()["active"], 20), "the run never started"
        say("steps in all", progress()["total_steps"])
        per = progress()["total_steps"] // 4
        for n in (1, 2, 3):
            assert until(lambda: progress()["step"] >= per * n), "no progress"
            until(lambda: tiles.count() >= n, 4)
            pg.wait_for_timeout(1500)
            say(
                "after",
                n,
                "pictures: tiles",
                tiles.count(),
                "stage",
                stage(),
                "seconds since Generate",
                round(time.time() - t0 - 1.5, 1),
            )
            pg.screenshot(path = str(out / f"{label}_{n}_done.png"))
        assert until(lambda: not progress()["active"])
        until(lambda: tiles.count() >= 4, 15)
        pg.wait_for_timeout(2000)
        say("at the end: tiles", tiles.count(), "stage", stage(), round(time.time() - t0, 1))
        pg.screenshot(path = str(out / f"{label}_4_done.png"))
        g = gallery()
        say(
            "gallery newest first (seed, index, batch, seconds, count)",
            [
                (
                    i["seed"],
                    i["batch_index"],
                    i["batch_size"],
                    round(i["generation_seconds"], 1),
                    i["generation_count"],
                )
                for i in g
            ],
        )
        if [i["seed"] for i in g] != [10, 9, 8, 7]:
            bad.append("order")
        n0 = tiles.count()
        start("A second set, stopped", 21, 4)
        assert until(lambda: progress()["step"] >= 2 * per + 1)
        pg.locator("button").filter(has_text = re.compile(r"^\s*Stop")).first.click(timeout = 8000)
        until(lambda: not progress()["active"])
        pg.wait_for_timeout(3000)
        say(
            "Stop after two of four: new tiles",
            tiles.count() - n0,
            "gallery",
            [i["seed"] for i in gallery()][:4],
        )
        pg.screenshot(path = str(out / f"{label}_stop.png"))
        n0 = tiles.count()
        start("A third set, page reloaded", 41, 4)
        assert until(lambda: progress()["step"] >= per + 1)
        pg.reload(wait_until = "domcontentloaded")
        until(lambda: tiles.count() >= n0, 20)
        pg.wait_for_timeout(2500)
        say(
            "reload after one picture: new tiles", tiles.count() - n0, "at step", progress()["step"]
        )
        assert until(lambda: progress()["step"] >= 3 * per)
        pg.wait_for_timeout(2500)
        say(
            "reloaded page after three pictures: new tiles",
            tiles.count() - n0,
            "still running",
            progress()["active"],
        )
        pg.screenshot(path = str(out / f"{label}_reload.png"))
        until(lambda: not progress()["active"])
        pg.wait_for_timeout(2500)
        say("reloaded page at the end: new tiles", tiles.count() - n0)
        ready()
        n0 = tiles.count()
        g0 = len(gallery())
        start("Two runs of two", 61, 2, 2)
        assert until(lambda: progress()["step"] >= per)
        pg.wait_for_timeout(1500)
        say("runs 2 x batch 2, first picture done: new tiles", tiles.count() - n0)
        tiles.last.click()
        pg.wait_for_timeout(1000)
        kept = stage()
        until(lambda: len(gallery()) >= g0 + 4, 90)
        pg.wait_for_timeout(2500)
        say(
            "runs end: new tiles",
            tiles.count() - n0,
            "picture picked during the run stays",
            stage() == kept,
            kept,
        )
        g = gallery()
        say(
            "gallery newest first",
            [i["seed"] for i in g][:6],
            "duplicates",
            len(g) - len({i["id"] for i in g}),
        )
        pg.screenshot(path = str(out / f"{label}_runs.png"))
    except Exception as e:
        bad.append(str(e)[:400])
        pg.screenshot(path = str(out / f"{label}_FAILED.png"))
        print(pg.inner_text("body")[:1500])
    c.close()
    b.close()
say("problems", bad)
sys.exit(1 if bad else 0)
