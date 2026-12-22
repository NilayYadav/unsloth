"""Real Studio server (run.run_server) with auth overridden and a debug route. argv: BACKEND PORT"""

import os, sys, threading, time

backend, port = sys.argv[1], int(sys.argv[2])
os.chdir(backend)
sys.path.insert(0, backend)
T0 = time.time()
import run  # noqa: E402
import main  # noqa: E402

HEAVY = (
    "torch",
    "torch._dynamo",
    "transformers",
    "diffusers",
    "diffusers.models.transformers",
    "torchao",
    "peft",
    "datasets",
    "sklearn",
    "bitsandbytes",
    "pandas",
    "scipy",
    "accelerate",
    "unsloth_zoo",
)


def rss():
    try:
        import psutil
        return psutil.Process().memory_info().rss >> 20
    except Exception:
        return None


def frames():
    names = {t.ident: t.name for t in threading.enumerate()}
    out = {}
    for i, f in sys._current_frames().items():
        r = []
        while f is not None and len(r) < 400:
            fn = f.f_code.co_filename.replace("\\", "/")
            if "importlib" not in fn:
                r.append("%s:%d:%s" % ("/".join(fn.split("/")[-3:]), f.f_lineno, f.f_code.co_name))
            f = f.f_back
        out[names.get(i, str(i))] = r
    return out


def sampler():
    # PROBE_STACKS=file: every 0.5 s the stacks of the request and warm threads
    import json
    with open(os.environ["PROBE_STACKS"], "w") as fh:
        while True:
            time.sleep(0.5)
            fh.write(
                json.dumps(
                    [
                        round(time.time() - T0, 2),
                        {
                            k: v
                            for k, v in frames().items()
                            if "warm" in k or "AnyIO" in k or "asyncio" in k
                        },
                    ]
                )
                + "\n"
            )
            fh.flush()


if os.environ.get("PROBE_STACKS"):
    threading.Thread(target = sampler, daemon = True).start()


@main.app.middleware("http")
async def dbg(request, call_next):
    if request.url.path == "/__dbg":
        from starlette.responses import JSONResponse
        if request.query_params.get("gate"):  # GATE: what the page decided from
            from starlette.concurrency import run_in_threadpool
            from core.inference.media_model_index import available_media_model_ids as av
            from utils import host_memory, torch_warmup as tw

            return JSONResponse(
                {
                    "ids": [
                        await run_in_threadpool(av, t) for t in ("text-to-image", "text-to-video")
                    ],
                    "through_diffusers": await run_in_threadpool(
                        tw._a_local_model_would_load_through_diffusers
                    ),
                    "free": host_memory.usable_host_ram_mib(),
                }
            )
        return JSONResponse(
            {
                "mods": [m for m in HEAVY if m in sys.modules],
                "n": len(sys.modules),
                "rss": rss(),
                "threads": [t.name for t in threading.enumerate()],
            }
        )
    return await call_next(request)


def stacks():
    import faulthandler
    faulthandler.dump_traceback_later(
        float(os.environ.get("PROBE_DUMP_S", "240")), exit = False, file = sys.stderr
    )


stacks()
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

fe = (
    Path(os.environ["PROBE_DIST"])
    if os.environ.get("PROBE_DIST")
    else Path(tempfile.mkdtemp(prefix = "probe_dist_"))
)
if not (fe / "index.html").exists():
    (fe / "assets").mkdir()
    (fe / "index.html").write_text("<html><head></head><body></body></html>")
run.run_server(
    frontend_path = fe,
    password = "probe-Pass-1234!",
    host = "127.0.0.1",
    port = port,
    silent = False,
    emit_tauri_port = False,
    abort_if_own_studio = False,
)
import signal  # noqa: E402


def handler(signum, frame):  # as run.py's __main__
    for n in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, n):
            signal.signal(getattr(signal, n), signal.SIG_DFL)
    run._note_quit_signal()
    run._graceful_shutdown(run._server)
    run._shutdown_event.set()


for n in ("SIGINT", "SIGTERM", "SIGBREAK"):
    if hasattr(signal, n):
        signal.signal(getattr(signal, n), handler)
print("PROBE_READY %.2f" % (time.time() - T0), flush = True)
while not run._shutdown_event.is_set():
    run._shutdown_event.wait(timeout = 1)
print("PROBE_SHUTDOWN", flush = True)
run._wait_for_server_shutdown()
run._exit_without_finalizing()
