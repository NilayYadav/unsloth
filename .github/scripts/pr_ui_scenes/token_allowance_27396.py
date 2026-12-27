"""EXPECT: Both Accounts show 25K API tokens. Only AFTER shows 25% of a
100K daily limit, then a reached 25K limit and Continue once in Chat's sidebar.
"""

import os
from pathlib import Path
import re
import subprocess
from urllib.error import HTTPError

from pr_ui_scenes._common import api_get
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat


ROUTE = "/api/settings/token-limit"
SEED = """
import os, time
from pathlib import Path
from storage.studio_db import studio_db_path
from storage.api_usage_db import ApiUsageReceipt, record_api_usage

assert studio_db_path().resolve().is_relative_to(Path(os.environ["UNSLOTH_STUDIO_HOME"]).resolve())
record_api_usage(ApiUsageReceipt(
    id="uidiff-27396", subject="unsloth", endpoint="/v1/chat/completions",
    model="Qwen3", status="completed", prompt_tokens=20000, completion_tokens=5000,
    total_tokens=25000, created_at=int(time.time()*1000), via_api_key=True,
))
"""
METER = """
from core.inference.usage_cap import LOCAL, ModelCall, standing
if not standing().meters[0].used:
    with ModelCall(LOCAL, {"messages":[{"role":"user", "content":"Hello"}]}) as call:
        call.read({"usage": {"prompt_tokens":20000, "completion_tokens":5000}})
"""


async def account(page):
    await page.get_by_role("button", name = "Settings", exact = True).click()
    dialog = page.get_by_role("dialog")
    await dialog.get_by_test_id("settings-tab-profile").click()
    await dialog.get_by_role("heading", name = "Account", exact = True).wait_for()
    await dialog.get_by_role("button", name = "Export CSV", exact = True).wait_for()
    await dialog.get_by_text(re.compile(r"^25([,.]0)?[Kk]$|^25,000$")).first.wait_for()
    await page.evaluate("document.fonts.ready")
    return dialog


async def save_limit(page, amount, enabled):
    label = "Edit" if enabled else "Set limit"
    card = page.locator('section[data-settings-label="Token limit"]')
    await card.get_by_role("button", name = label, exact = True).click()
    form = page.get_by_role("dialog", name = "Token limit", exact = True)
    unit = await form.get_by_label("Unit", exact = True).inner_text()
    divisor = {"million": 1_000_000, "thousand": 1_000}[unit.strip()]
    await form.get_by_role("textbox", name = "Tokens", exact = True).fill(str(amount / divisor))
    async with page.expect_response(
        lambda r: r.url.endswith(ROUTE) and r.request.method == "PUT"
    ) as result:
        await form.get_by_role("button", name = "Save", exact = True).click()
    response = await result.value
    assert response.ok, response.status
    status = await response.json()
    assert status["enabled"] and status["period"] == "daily" and status["tokens"] == amount
    await form.wait_for(state = "hidden")
    return status


async def drive(
    session,
    out_dir,
    label,
    *,
    backend = None,
):
    after = label == "AFTER"
    repo = Path(os.environ["WORKSPACE"]) / "temp" / f"uidiff27396_{label.lower()}"

    def seed(script):
        subprocess.run(
            [session.home / "unsloth_studio/bin/python", "-c", script],
            cwd = backend or repo / "studio/backend",
            check = True,
            env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(session.home)},
        )

    seed(SEED)
    totals = api_get(session, "/api/profile/stats")["totals"]
    assert totals["apiTokens"] == totals["totalTokens"] == 25_000, totals
    facts = {"profile_api_tokens": totals["apiTokens"]}
    shots = [out_dir / f"{label.lower()}_{key}.png" for key in ("account", "sidebar")]
    init = seed_init_script(session, [], connections_enabled = False)
    async with open_chat(session.base_url, init_scripts = [init], viewport = (1210, 1050)) as sp:
        p = sp.page
        try:
            dlg = await account(p)
            title = dlg.get_by_text("Token limit", exact = True)
            if after:
                await title.wait_for()
                await save_limit(p, 100_000, api_get(session, ROUTE)["enabled"])
                seed(SEED + METER)
                await p.reload(wait_until = "domcontentloaded")
                dlg = await account(p)
                card = dlg.locator('section[data-settings-label="Token limit"]')
                await card.get_by_text("25%", exact = True).wait_for()
                await card.locator('[title="25,000"]').wait_for()
                status = api_get(session, ROUTE)
                assert status["enabled"] and status["period"] == "daily"
                assert status["meters"] == [
                    {"scope": "all", "used": 25_000, "limit": 100_000, "reached": False}
                ], status
                facts.update(used = status["meters"][0]["used"], cap = status["tokens"])
            else:
                assert not await title.count()
                try:
                    api_get(session, ROUTE)
                except HTTPError as exc:
                    assert exc.code == 404
                else:
                    raise AssertionError("Unexpected token-limit route on base")
            facts["limit_card"] = await title.count()
            anchor = dlg.locator('[data-settings-label="Password"]').first
            await anchor.evaluate("el => el.scrollIntoView({block:'start', behavior:'instant'})")
            await dlg.locator("[data-settings-main-scroll]").evaluate("el => el.scrollTop -= 16")
            await p.mouse.move(1, 1)
            await dlg.screenshot(path = shots[0], animations = "disabled")
            if after:
                status = await save_limit(p, 25_000, True)
                assert status["meters"][0]["reached"] and status["extra_reply"] == "available"
            await p.set_viewport_size({"width": 1050, "height": 670})
            await p.reload(wait_until = "domcontentloaded")
            await p.locator("form:has(textarea) textarea").first.wait_for()
            await p.get_by_text(re.compile(r"^Loading(…|\.\.\.)$")).first.wait_for(state = "hidden")
            dismiss = p.locator("[data-composer-announcement] button[aria-label]")
            if await dismiss.is_visible():
                await dismiss.click()
            ring = p.get_by_role("button", name = "Token limit: Reached", exact = True)
            if after:
                await (
                    p.locator("span[aria-hidden=true]")
                    .filter(has_text = re.compile("^Token limit reached"))
                    .first.wait_for()
                )
                await ring.click()
                pop = p.locator('[aria-label="Token limit"]').filter(has_text = "Reached")
                await pop.get_by_role("button", name = "Continue once", exact = True).wait_for()
                await pop.get_by_role("button", name = "Change limit", exact = True).wait_for()
            else:
                assert not await ring.count()
            facts["sidebar_reached"] = await ring.count()
            await p.mouse.move(1, 1)
            await p.evaluate("document.fonts.ready")
            await p.screenshot(path = shots[1], animations = "disabled")
        except Exception:
            await p.screenshot(path = out_dir / f"{label.lower()}_failure.png")
            raise
    return shots, facts
