"""Real browser: open /images or /video on a fresh server; every API request's wait. args: like probe.py + --route"""

import json, os, sys, time, statistics
from pathlib import Path
import probe as P
from types import SimpleNamespace as NS
from playwright.sync_api import sync_playwright

sides = [x.split("=", 1) for x in sys.argv[1].split(",")]
hub, out, reps, routes = (
    Path(sys.argv[2]).resolve(),
    Path(sys.argv[3]).resolve(),
    int(sys.argv[4]),
    sys.argv[5].split(","),
)
out.mkdir(parents = True, exist_ok = True)
a = NS(out = str(out), python = sys.executable, env_extra = {})
rows = []
with sync_playwright() as pw:
    br = pw.chromium.launch()
    for rep in range(reps):
        for route in routes:
            for side, be in sides if rep % 2 == 0 else sides[::-1]:
                s = P.Srv(a, side, Path(be).resolve(), f"page_{side}_{route}_{rep}", hub)
                try:
                    ctx = br.new_context(viewport = {"width": 1400, "height": 900})
                    tok = P.TOK[s.p]
                    ctx.add_init_script(
                        f"localStorage.setItem('unsloth_auth_token', {json.dumps(tok)});"
                    )
                    pg = ctx.new_page()
                    base = f"http://127.0.0.1:{s.p}"
                    pg.goto(base + "/chat")
                    pg.wait_for_timeout(6000)
                    m0 = s.dbg()["mods"]
                    th0 = s.dbg()["threads"]
                    reqs = []
                    t0 = time.time()

                    def fin(r):
                        t = r.timing
                        reqs.append(
                            (
                                r.url.replace(base, ""),
                                round(r.timing["startTime"] / 1000 - t0, 2),
                                round(
                                    t["responseEnd"]
                                    if t["responseEnd"] >= 0
                                    else t["responseStart"],
                                    0,
                                ),
                            )
                        )

                    pg.on("requestfinished", fin)
                    link = pg.locator(f'a[href="/{route}"]').first
                    if link.count():
                        link.click()
                    else:
                        pg.goto(f"{base}/{route}")
                    lags = pg.evaluate(
                        """() => new Promise(r => { const g=[]; let l=performance.now(); const e=l+14000; const f=()=>{const n=performance.now(); g.push(n-l); l=n; n<e?setTimeout(f,16):r(Math.max(...g))}; f(); })"""
                    )
                    pg.screenshot(path = str(out / f"{side}_{route}_{rep}.png"))
                    api = [r for r in reqs if r[0].startswith(("/api", "/v1"))]
                    first = {}
                    for u, st, ms in sorted(api, key = lambda r: r[1]):
                        first.setdefault(
                            u.split("?")[0] + ("?archived" if "archived=true" in u else ""),
                            (st, ms),
                        )
                    row = dict(
                        side = side,
                        route = route,
                        rep = rep,
                        url = pg.url,
                        chat_mods = m0,
                        chat_warm = "media-page-warm" in th0,
                        mods = s.dbg()["mods"],
                        first = first,
                        max_ms = max([x[2] for x in api], default = None),
                        n = len(api),
                        last_first = max(
                            (st * 1000 + ms for st, ms in first.values() if st < 5), default = None
                        ),
                    )
                    rows.append(row)
                    print("ROW", json.dumps(row), flush = True)
                    ctx.close()
                except Exception as e:
                    print("ERR", side, route, repr(e)[:600], flush = True)
                finally:
                    s.kill()
    br.close()
(out / "page.json").write_text(json.dumps(rows, indent = 1))
