from pr_ui_scenes._common import api_delete, api_post
from pr_ui_scenes.chat_stream_content_parity import (
    _SETTINGS,
    _HEAD,
    _DONE,
    _delta,
    _ScriptedStreamServer,
    SHIM,
    _await_stream_end,
)
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat, send_prompt


async def drive(session, out_dir, label, **kwargs):
    model = "reply-example"
    pid = api_post(
        session,
        "/api/providers/",
        {
            "provider_type": "openai",
            "display_name": "Reply example",
            "base_url": None,
            "models": [model],
            "available_models": [model],
        },
    )["id"]
    reply = "Kind regards,\n**Anna Miller**\nMarketing Manager\nNorthwind Studio"
    server = _ScriptedStreamServer(
        [[(0, _HEAD), (0.1, _delta(reply)), (1, _delta("", finish = "stop")), (0.05, _DONE)]]
    )
    try:
        init = seed_init_script(
            session,
            [],
            connections_enabled = True,
            extra_local_storage = {
                **_SETTINGS,
                "unsloth_chat_last_external_checkpoint": f"external::{pid}::{model}",
            },
        )
        shim = SHIM.replace("__SOURCE__", f"http://127.0.0.1:{server.port}/stream")
        async with open_chat(
            session.base_url,
            init_scripts = [init, shim],
            bypass_csp = True,
            viewport = (1280, 900),
            video_dir = out_dir / "video",
            video_name = label,
        ) as sp:
            page = sp.page
            await page.wait_for_function(
                "id => (localStorage.getItem('unsloth_chat_external_providers') || '').includes(id)",
                arg = str(pid),
                timeout = 60000,
            )
            await send_prompt(
                sp, "Write an email sign-off with my name, role and company on separate lines."
            )
            bubble = page.locator('[data-role="assistant"] .aui-assistant-message-content').last
            await bubble.get_by_text("Northwind Studio", exact = False).first.wait_for(timeout = 60000)
            await _await_stream_end(page, 0)
            assert server.served == [0]
            await page.evaluate("document.fonts.ready")
            p = bubble.locator("p").filter(has_text = "Anna Miller").first
            facts = {"reply": await p.inner_text(), "breaks": await p.locator("br").count()}
            assert facts["reply"].split() == reply.replace("**", "").split(), facts
            assert facts["breaks"] == (0 if label.upper() == "BEFORE" else 3), facts
            box = await p.bounding_box()
            shot = out_dir / f"{label}_signature.png"
            await page.screenshot(
                path = shot,
                animations = "disabled",
                clip = {
                    "x": box["x"] - 12,
                    "y": box["y"] - 10,
                    "width": 565,
                    "height": 135,
                },
            )
            return [shot], facts
    finally:
        server.close()
        api_delete(session, f"/api/providers/{pid}")
