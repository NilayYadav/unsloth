from io import BytesIO

from PIL import Image

from pr_ui_scenes._common import api_get, api_post
from pr_ui_scenes.chat_export_filename import CREATED_AT_MS, MODEL_ID, THREAD_ID, _put
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat


async def drive(session, out_dir, label, **kwargs):
    title = "Email signature"
    api_post(
        session,
        "/api/chat/threads",
        {
            "id": THREAD_ID,
            "title": title,
            "modelType": "base",
            "modelId": MODEL_ID,
            "createdAt": CREATED_AT_MS,
            "updatedAt": CREATED_AT_MS,
        },
    )
    reply = "Kind regards,\n**Anna Miller**\nMarketing Manager\nNorthwind Studio"
    turns = [
        (
            "u1",
            None,
            "user",
            "Write an email sign-off with my name, role and company on separate lines.",
        ),
        ("a1", "u1", "assistant", reply),
    ]
    for i, (mid, parent, role, text) in enumerate(turns):
        mid = f"{THREAD_ID}-{mid}"
        _put(
            session,
            f"/api/chat/threads/{THREAD_ID}/messages/{mid}",
            {
                "id": mid,
                "threadId": THREAD_ID,
                "parentId": f"{THREAD_ID}-{parent}" if parent else None,
                "role": role,
                "content": [{"type": "text", "text": text}],
                "createdAt": CREATED_AT_MS + i + 1,
            },
        )
    assert api_get(session, f"/api/chat/threads/{THREAD_ID}")["title"] == title
    init = seed_init_script(session, [])
    async with open_chat(
        session.base_url,
        init_scripts = [init],
        viewport = (1280, 900),
        video_dir = out_dir / "video",
        video_name = label,
    ) as sp:
        page = sp.page
        await page.goto(
            f"{session.base_url}/chat?thread={THREAD_ID}", wait_until = "domcontentloaded"
        )
        p = (
            page.locator('[data-role="assistant"] .aui-assistant-message-content p')
            .filter(has_text = "Anna Miller")
            .first
        )
        try:
            await p.wait_for(state = "visible", timeout = 60000)
        except Exception:
            print((await page.locator("body").inner_text())[:800])
            raise
        await page.evaluate("async () => {await document.fonts.ready}")
        await p.scroll_into_view_if_needed()
        facts = {"reply": await p.inner_text(), "breaks": await p.locator("br").count()}
        assert facts["reply"].split() == reply.replace("**", "").split(), facts
        assert facts["breaks"] == (0 if label == "BEFORE" else 3), facts
        raw = Image.open(BytesIO(await p.screenshot(animations = "disabled"))).convert("RGB")
        width = await p.evaluate("""p => {
            const r = document.createRange(); r.selectNodeContents(p);
            return r.getBoundingClientRect().right - p.getBoundingClientRect().left;
        }""")
        assert width <= 560 and raw.height <= 125, (width, raw.size)
        shot = out_dir / f"{label}_signature.png"
        canvas = Image.new("RGB", (588, 153), raw.getpixel((0, 0)))
        canvas.paste(raw.crop((0, 0, min(560, raw.width), raw.height)), (14, 14))
        canvas.save(shot)
        return [shot], facts
