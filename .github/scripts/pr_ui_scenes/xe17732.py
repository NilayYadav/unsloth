import os, sys, subprocess, json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from studio_test_kit.auth import seed_init_script


async def drive(session, out_dir, label, **kw):
    ws = Path(os.environ["WORKSPACE"])
    d = ws / "temp/xe17732"
    rev = (session.home / ".uidiff_sha").read_text().strip()
    home = out_dir / "webkit-home"
    home.mkdir(exist_ok = True)
    image = out_dir / "chat.png"
    script = (
        "if(location.origin==="
        + json.dumps(session.base_url)
        + "){"
        + seed_init_script(session, [])
        + """
    let attempts=0;
    const ready=setInterval(()=>{
      const skip=[...document.querySelectorAll('button')].find(x=>x.innerText.trim()==='Skip setup');
      if(skip){skip.click();attempts=0;return}
      if(++attempts<12 || document.querySelector('[role=dialog]'))return;
      if (location.pathname.includes('/chat') && document.body?.innerText?.length>30 &&
        document.querySelector('textarea,[contenteditable=true],[data-slot=chat-composer]')) {
        document.title='XE_CHAT_READY';
        clearInterval(ready);
      }
    },300);
    }"""
    )
    env = {
        k: os.environ[k] for k in ("PATH", "WORKSPACE", "LANG", "VIRTUAL_ENV") if k in os.environ
    }
    env.update(
        HOME = str(home),
        BUILD_HOME = os.environ["HOME"],
        XDG_CACHE_HOME = str(home / "cache"),
        XDG_CONFIG_HOME = str(home / "config"),
        TMPDIR = str(home),
        GDK_BACKEND = "x11",
        LIBGL_ALWAYS_SOFTWARE = "1",
        LP_NUM_THREADS = "2",
        SCENE_URL = session.base_url + "/chat",
        SCREENSHOT = str(image),
        CAPTURE_WEBKIT = str(d / "capture"),
        SETTING = "Auto",
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_NO_LOCAL_GPU = "1",
    )
    cmd = [
        "xvfb-run",
        "-a",
        "-s",
        "-screen 0 1280x900x24",
        str(ws / "bin/python"),
        str(d / "check.py"),
        rev,
    ]
    r = subprocess.run(cmd, env = env, input = script, text = True, stdout = subprocess.PIPE, timeout = 180)
    print(r.stdout, flush = True)
    r.check_returncode()
    assert "CHAT_READY" in r.stdout
    lines = [line for line in r.stdout.splitlines() if line.startswith("SHM=")]
    assert len(lines) == 1
    expected = "unset" if label == "BEFORE" else "1"
    assert lines[0] == f"SHM={expected} COMPOSITING_OFF={expected}"
    screen = Image.open(image).convert("RGB")
    canvas = Image.new("RGB", (screen.width, screen.height + 128), "#142231")
    canvas.paste(screen, (0, 0))
    draw = ImageDraw.Draw(canvas)
    for i, txt in enumerate(
        [
            "Linux X11  /  WebKitGTK 2.52.6  /  Auto  /  One simulated Intel xe GPU",
            "WEBKIT_DMABUF_RENDERER_FORCE_SHM = " + expected,
            "WEBKIT_DISABLE_COMPOSITING_MODE = " + expected,
        ]
    ):
        draw.text(
            (24, screen.height + 14 + i * 35),
            txt,
            fill = "#e6f0ff" if i == 0 else "#7ddfc4",
            font = ImageFont.truetype("DejaVuSansMono.ttf", 23),
        )
    out = out_dir / "webkit.png"
    canvas.save(out)
    return [out], {"chat_ready": True, "webkit_env": lines[0], "_sha": rev}
