"""Page-open import probe. python probe.py --side NAME=BACKEND ... --python PY --hub HUB --out DIR --scen a,b --reps N
Scenarios: open | load:<delay_s> | both:<delay_s> | exit:<delay_s> | term:<delay_s> | chat | none (no model)"""

import argparse, http.client, json, os, shutil, signal, socket, statistics, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIN = os.name == "nt"


USED = set()


def port():
    while True:
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        p = s.getsockname()[1]
        s.close()
        if p not in USED:
            USED.add(p)
            return p


TOK = {}


def hdr(p):
    return {
        "content-type": "application/json",
        **({"authorization": "Bearer " + TOK[p]} if p in TOK else {}),
    }


def req(
    p,
    method,
    path,
    body = None,
    timeout = 120,
):
    c = http.client.HTTPConnection("127.0.0.1", p, timeout = timeout)
    t = time.perf_counter()
    try:
        c.request(method, path, json.dumps(body) if body is not None else None, hdr(p))
        r = c.getresponse()
        b = r.read()
        return r.status, b, (time.perf_counter() - t) * 1000
    finally:
        c.close()


def summ(rows, t0, t1):
    v = sorted(ms for t, ms, _ in rows if t0 <= t < t1)
    if not v:
        return None
    return {
        "n": len(v),
        "p50": round(statistics.median(v), 1),
        "p95": round(v[int(0.95 * (len(v) - 1))], 1),
        "max": round(v[-1], 1),
        "over200": sum(x > 200 for x in v),
        "bad": sum(s != 200 for t, _, s in rows if t0 <= t < t1),
    }


class Beat:
    """Each path is asked every `every` s, never two in flight for one path (a page polls like that)."""

    PATHS = {
        "liveness": ("/api/liveness", 0.05),
        "gallery": ("/api/inference/images/gallery?offset=1&limit=50", 0.25),
        "img_status": ("/api/inference/images/status", 0.25),
        "loras": ("/api/models/diffusion-loras", 0.5),
        "health": ("/api/health", 0.5),
    }

    def __init__(self, p):
        self.p, self.rows, self.stop = p, {k: [] for k in self.PATHS}, threading.Event()
        self.ths = [
            threading.Thread(target = self.run, args = (k, *v), daemon = True)
            for k, v in self.PATHS.items()
        ]
        for t in self.ths:
            t.start()

    def run(self, k, path, every):
        while not self.stop.is_set():
            t = time.perf_counter()
            try:
                st, _, ms = req(self.p, "GET", path)
            except Exception as e:
                st, ms = repr(e)[:60], (time.perf_counter() - t) * 1000
            self.rows[k].append((t, ms, st))
            self.stop.wait(max(0, every - (time.perf_counter() - t)))

    def end(self):
        self.stop.set()
        for t in self.ths:
            t.join(130)


def chat(p, mock, n, out):
    """Stream n mock tokens through /v1/chat/completions; first-token time and the longest gap between chunks."""
    c = http.client.HTTPConnection("127.0.0.1", p, timeout = 180)
    t0 = last = time.perf_counter()
    gaps = []
    first = None
    txt = b""
    body = {
        "model": "mock",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "max_tokens": n,
        "enable_tools": False,
        "provider_type": "custom",
        "external_model": "mock",
        "provider_base_url": f"http://127.0.0.1:{mock}/v1",
    }
    try:
        c.request("POST", "/v1/chat/completions", json.dumps(body), hdr(p))
        r = c.getresponse()
        if r.status != 200:
            out.update(status = r.status, err = r.read()[:400].decode("utf8", "replace"))
            return
        while True:
            line = r.readline()
            if not line:
                break
            if b'"content"' in line:
                now = time.perf_counter()
                if first is None:
                    first = now - t0
                else:
                    gaps.append((now, now - last))
                last = now
                txt += line[-0:]
        out.update(
            status = 200,
            t0 = t0,
            first_ms = round(1000 * (first or -1), 1),
            n = len(gaps) + 1,
            max_gap_ms = round(1000 * max((g for _, g in gaps), default = 0), 1),
            gaps_over200 = sum(g > 0.2 for _, g in gaps),
            total_s = round(time.perf_counter() - t0, 2),
        )
    except Exception as e:
        out.update(err = repr(e)[:200])
    finally:
        c.close()


class Srv:
    def __init__(
        self,
        a,
        side,
        backend,
        tag,
        hub,
        env = None,
        watch = False,
    ):
        self.home = Path(a.out) / f"home_{tag}"
        shutil.rmtree(self.home, ignore_errors = True)
        self.home.mkdir(parents = True)
        self.p = port()
        self.logp = Path(a.out) / f"{tag}.log"
        self.log = open(self.logp, "wb")
        e = dict(
            os.environ,
            UNSLOTH_HOME = str(self.home),
            HOME = str(self.home),
            XDG_CACHE_HOME = str(self.home / "cache"),
            HF_XET_CACHE = str(self.home / "xet"),
            USERPROFILE = str(self.home),
            UNSLOTH_STUDIO_HOME = str(self.home / "studio"),
            HF_HOME = str(self.home / "hf"),
            HF_HUB_CACHE = str(hub),
            HF_HUB_OFFLINE = "1",
            UNSLOTH_DISABLE_UPDATE_CHECK = "1",
            UNSLOTH_DISABLE_MLX_AUTOREPAIR = "1",
            PYTHONUNBUFFERED = "1",
            PYTHONIOENCODING = "utf-8",
            PYTHONUTF8 = "1",
            LOG_LEVEL = "DEBUG",
            UNSLOTH_DIFFUSION_CPU_GGUF_DIFFUSERS_FALLBACK = "1",
            CUDA_VISIBLE_DEVICES = "",
        )
        for k in (
            "HUGGINGFACE_HUB_CACHE",
            "HF_ASSETS_CACHE",
            "HF_DATASETS_CACHE",
            "TRANSFORMERS_CACHE",
        ):
            e.pop(k, None)
        e.update(a.env_extra)
        e.update(env or {})
        kw = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
            if WIN
            else {"start_new_session": True}
        )
        self.t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            [
                *getattr(a, "wrap", "").split(),
                a.python,
                "-X",
                "faulthandler",
                str(HERE / "srv.py"),
                str(backend),
                str(self.p),
            ],
            stdout = self.log,
            stderr = subprocess.STDOUT,
            env = e,
            **kw,
        )
        while True:
            if self.proc.poll() is not None:
                raise SystemExit(f"{tag}: server died rc {self.proc.returncode}\n" + self.tail(60))
            try:
                if req(self.p, "GET", "/api/liveness", timeout = 5)[0] == 200:
                    break
            except OSError:
                pass
            if time.perf_counter() - self.t0 > 300:
                raise SystemExit(f"{tag}: no server\n" + self.tail(60))
            time.sleep(0.1)
        self.ready = time.perf_counter() - self.t0
        st, b, _ = req(
            self.p,
            "POST",
            "/api/auth/login",
            {"username": "unsloth", "password": "probe-Pass-1234!"},
        )
        if st != 200:
            raise SystemExit(f"{tag}: login {st} {b[:300]}")
        TOK[self.p] = json.loads(b)["access_token"]

    def text(self):
        self.log.flush()
        return self.logp.read_text("utf8", "replace")

    def tail(self, n):
        return "\n".join(self.text().splitlines()[-n:])

    def dbg(self):
        return json.loads(req(self.p, "GET", "/__dbg")[1])

    def get(self, path):
        s, b, _ = req(self.p, "GET", path)
        return (
            json.loads(b)
            if s == 200
            else {"_status": s, "_body": b[:300].decode("utf8", "replace")}
        )

    def kill(self):
        if self.proc.poll() is None:
            if WIN:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(self.proc.pid)], capture_output = True
                )
            else:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except OSError:
                    pass
            self.proc.wait(30)
        self.log.close()
        shutil.rmtree(self.home, ignore_errors = True)


PAGE = [
    "/api/inference/images/status",
    "/api/inference/images/load-progress",
    "/api/inference/images/queue",
    "/api/inference/images/info",
    "/api/inference/images/gallery?offset=0&limit=1&archived=true",
    "/api/inference/images/gallery?offset=0&limit=50&archived=false",
    "/api/inference/images/generate-progress",
    "/api/models/diffusion-loras",
    "/api/system",
    "/api/engines",
]


def open_page(
    p,
    rec,
    paths = PAGE,
):
    def one(x):
        try:
            s, _, ms = req(p, "GET", x)
        except Exception as e:
            s, ms = repr(e)[:80], -1
        rec[x.split("/api/")[-1]] = [s, round(ms, 1)]

    th = [threading.Thread(target = one, args = (x,)) for x in paths]
    for t in th:
        t.start()
    return th


def wait_import(s, limit):
    """Seconds until the media-page-warm thread is gone (0 = never seen)."""
    t0 = time.perf_counter()
    seen = False
    while time.perf_counter() - t0 < limit:
        try:
            th = s.dbg()["threads"]
        except Exception:
            continue
        if "media-page-warm" in th:
            seen = True
        elif seen:
            return round(time.perf_counter() - t0, 2)
        elif time.perf_counter() - t0 > 4:
            return 0
        time.sleep(0.1)
    return -1


def do_load(s, kind, model, res):
    t = time.perf_counter()
    try:
        st, b, ms = req(
            s.p,
            "POST",
            f"/api/inference/{kind}/load",
            {"model_path": model, "model_kind": "pipeline"},
            timeout = 600,
        )
        res["post"] = [st, round(ms)]
        if st != 200:
            res["err"] = b[:400].decode("utf8", "replace")
            return
        while time.perf_counter() - t < 400:
            pr = s.get(f"/api/inference/{kind}/load-progress")
            ph = pr.get("phase")
            if ph == "ready":
                res["load_s"] = round(time.perf_counter() - t, 2)
                return
            if ph == "error" or (ph is None and time.perf_counter() - t > 20):
                res["err"] = json.dumps(pr)[:500]
                return
            time.sleep(0.1)
        res["err"] = "TIMEOUT 400 s"
    except Exception as e:
        res["err"] = repr(e)[:300]


def gen(s, res):
    t = time.perf_counter()
    st, b, _ = req(
        s.p,
        "POST",
        "/api/inference/images/generate",
        {"prompt": "a cat", "width": 256, "height": 256, "steps": 2, "seed": 1, "guidance": 1.0},
        timeout = 600,
    )
    res["gen"] = [st, round(time.perf_counter() - t, 2)]
    if st != 200:
        res["gen_err"] = b[:400].decode("utf8", "replace")
        return
    try:
        import hashlib

        im = json.loads(b)["images"][0]
        st, png, _ = req(s.p, "GET", f"/api/inference/images/gallery/{im['id']}/file")
        res["png"] = [st, len(png)]
        from PIL import Image
        import io

        res["pix"] = hashlib.sha256(
            Image.open(io.BytesIO(png)).convert("RGB").tobytes()
        ).hexdigest()[:12]
    except Exception as e:
        res["pix"] = repr(e)[:120]


def run(a, side, backend, scen, rep):
    name, _, arg = scen.partition(":")
    d = float(arg or 0)
    tag = f"{side}_{scen.replace(':', '')}_{rep}"
    hub = Path(a.out) / "emptyhub" if name == "none" else Path(a.hub)
    hub.mkdir(exist_ok = True, parents = True)
    mp = port()
    mock = subprocess.Popen([sys.executable, str(HERE / "mock.py"), str(mp)])
    s = Srv(
        a,
        side,
        backend,
        tag,
        hub,
        {"UNSLOTH_STUDIO_MEDIA_PAGE_WARM": "0"} if name == "off" else None,
    )
    r = {"side": side, "scen": scen, "rep": rep, "ready_s": round(s.ready, 2)}
    try:
        time.sleep(2)
        r["mods0"] = s.dbg()
        if name == "chat":
            c = {}
            chat(s.p, mp, 50, c)
            time.sleep(8)
            r["chat"] = c
            r["mods1"] = s.dbg()
            return r
        if name in ("exit", "term"):
            open_page(s.p, r.setdefault("page", {}))
            time.sleep(d)
            r["mods1"] = s.dbg()
            t = time.perf_counter()
            if name == "exit":
                r["post"] = req(s.p, "POST", "/api/shutdown")[0]
            else:
                s.proc.send_signal(signal.CTRL_BREAK_EVENT if WIN else signal.SIGTERM)
            try:
                r["rc"] = s.proc.wait(90)
                r["exit_s"] = round(time.perf_counter() - t, 2)
            except subprocess.TimeoutExpired:
                r["exit_s"] = "TIMEOUT 90"
            r["tb"] = s.text().count("Traceback")
            r["fatal"] = [x for x in s.text().splitlines() if "Fatal" in x][:3]
            return r
        if a.light:
            Beat.PATHS = {"img_status": ("/api/inference/images/status", 1.0)}
        b = Beat(s.p)
        w = {}
        chat(s.p, mp, 20, w)
        time.sleep(3)
        t0 = time.perf_counter()
        c = {}
        ct = threading.Thread(target = chat, args = (s.p, mp, 1 if a.light else int(a.window * 45), c))
        ct.start()
        time.sleep(0.3)
        t1 = time.perf_counter()
        th = open_page(s.p, r.setdefault("page", {}))
        if name in ("open", "none", "off"):
            r["import_s"] = wait_import(s, 120)
            r["mods_import"] = s.dbg()
            time.sleep(max(0, a.window - (time.perf_counter() - t1)))
            t2 = time.perf_counter()
            r["mods1"] = s.dbg()
            r["gate"] = s.get("/__dbg?gate=1")
            c2 = {}
            ct.join(180)
            r["chat_open"] = c
            chat(s.p, mp, 50, c2)
            r["idle"] = {k: summ(v, t0 - 3, t0) for k, v in b.rows.items()}
            r["open"] = {k: summ(v, t1 - 0.05, t2) for k, v in b.rows.items()}
            if a.load_after and name != "none":
                c3 = {}
                ct = threading.Thread(target = chat, args = (s.p, mp, int(a.window * 45), c3))
                ct.start()
                t3 = time.perf_counter()
                r["img"] = {}
                do_load(s, "images", a.image, r["img"])
                t4 = time.perf_counter()
                gen(s, r["img"])
                r["during_load"] = {k: summ(v, t3 - 0.05, t4) for k, v in b.rows.items()}
                ct.join(180)
                r["chat_load"] = c3
                r["mods2"] = s.dbg()
        else:
            time.sleep(d)
            r["img"] = {}
            r["vid"] = {}
            ls = [threading.Thread(target = do_load, args = (s, "images", a.image, r["img"]))]
            if name == "both":
                ls.append(threading.Thread(target = do_load, args = (s, "video", a.video, r["vid"])))
            for x in ls:
                x.start()
            for x in ls:
                x.join()
            if r["img"].get("load_s") and name == "load":
                gen(s, r["img"])
            r["during_load"] = {
                k: summ(v, t1 + d - 0.05, time.perf_counter()) for k, v in b.rows.items()
            }
            ct.join(180)
            r["chat_open"] = c
            r["mods1"] = s.dbg()
        b.end()
        tx = s.text()
        r["log"] = [
            x[:300]
            for x in tx.splitlines()
            if any(
                k in x
                for k in (
                    "dynamo",
                    "prewarm",
                    "background diffusers",
                    "deadlock",
                    "partially init",
                    "circular",
                    "Traceback",
                    "media page",
                    "warm skipped",
                )
            )
        ][:25]
    finally:
        s.kill()
        mock.kill()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", action = "append", required = True)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--hub", required = True)
    ap.add_argument("--out", default = "probe_out")
    ap.add_argument("--scen", default = "open")
    ap.add_argument("--reps", type = int, default = 1)
    ap.add_argument("--window", type = float, default = 20)
    ap.add_argument("--image", default = "black-forest-labs/FLUX.2-klein-4B")
    ap.add_argument("--video", default = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    ap.add_argument("--light", action = "store_true")
    ap.add_argument("--wrap", default = "")
    ap.add_argument("--load-after", action = "store_true")
    ap.add_argument("--env", action = "append", default = [])
    a = ap.parse_args()
    a.env_extra = dict(x.split("=", 1) for x in a.env)
    a.out = str(Path(a.out).resolve())
    a.hub = str(Path(a.hub).resolve())
    Path(a.out).mkdir(parents = True, exist_ok = True)
    sides = [x.split("=", 1) for x in a.side]
    rows = []
    for rep in range(a.reps):
        for scen in a.scen.split(","):
            for side, be in sides if rep % 2 == 0 else sides[::-1]:
                t = time.time()
                try:
                    r = run(a, side, str(Path(be).resolve()), scen, rep)
                except BaseException as e:
                    r = {"side": side, "scen": scen, "rep": rep, "ERROR": repr(e)[:3000]}

                rows.append(r)
                print("ROW", json.dumps(r), flush = True)
                (Path(a.out) / "rows.json").write_text(json.dumps(rows, indent = 1))
                print(f"  took {time.time() - t:.0f}s", flush = True)


if __name__ == "__main__":
    main()
