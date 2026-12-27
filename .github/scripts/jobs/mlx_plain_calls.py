#!/usr/bin/env python3
"""Do plain JSON tool calls run in Studio with MLX and a real model? Runs from a checkout of unsloth on Apple Silicon.
Sends what the chat page sends to Studio's own /v1/chat/completions; every question Studio asks is answered with no.
The same chats once more with calls_in_plain_json off: there only a call behind the model's own marker may run."""

import argparse, hashlib, json, os, sys, tempfile, threading, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True)
    ap.add_argument("--model", default = "mlx-community/Llama-3.2-3B-Instruct-4bit")
    ap.add_argument("--ctx", type = int, default = 8192)
    ap.add_argument("--tries", type = int, default = 6)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    T0 = time.time()
    B = Path.cwd() / "studio/backend"
    os.environ["UNSLOTH_STUDIO_HOME"] = tempfile.mkdtemp(prefix = "home_")
    os.chdir(B)
    sys.path.insert(0, str(B))
    try:
        from utils.subprocess_compat import run_without_science_packages
        run_without_science_packages()
    except ImportError:
        pass
    from core.inference import (
        chat_template_helpers as H,
        tools as T,
        quoted_calls,
        safetensors_agentic,
        tool_call_parser,
    )
    from core.inference.orchestrator import get_inference_backend
    import routes.inference as R
    from state import tool_approvals as AP
    from storage import studio_db
    from utils.models.model_config import ModelConfig
    from utils.inference.inference_config import SAMPLING_FIELD_NAMES, resolve_effective_sampling
    from auth.authentication import authenticated_via_api_key, get_current_subject
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import importlib.metadata as M

    res = {
        "model": a.model,
        "versions": {n: M.version(n) for n in ("mlx", "mlx-lm", "transformers", "unsloth")},
        "rows": [],
        "files": {
            Path(m.__file__).name: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()[:12]
            for m in (H, quoted_calls, safetensors_agentic, tool_call_parser)
        },
    }
    print("TREE", res["files"], res["versions"], flush = True)
    app = FastAPI()
    app.include_router(R.router, prefix = "/v1")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    C = TestClient(app)
    level = "high"
    for lv, mode in (("high", "auto"), ("low", "software")):
        got = str(
            T.execute_tool(
                "terminal",
                {"command": "echo probe-$((40+2))"},
                session_id = "probe",
                tool_execution_mode = mode,
            )
        )
        print("SANDBOX", lv, repr(got[:160]), flush = True)
        if "probe-42" in got:
            level = lv
            break
    asked = []

    def no():
        while True:
            with AP._lock:
                waiting = [
                    x
                    for x in AP._pending.values()
                    if x["decision"] is None and not x["event"].is_set()
                ]
            for x in waiting:
                asked.append(1)
                x["decision"] = "deny"
                x["event"].set()
            time.sleep(0.1)

    threading.Thread(target = no, daemon = True).start()
    be = get_inference_backend()
    raw, depth = [], [0]

    def heard(gen):  # what the model itself wrote, one entry for each request
        def run(*x, **k):
            if depth[0]:
                yield from gen(*x, **k)
                return
            depth[0] += 1
            text = ""
            try:
                for t in gen(*x, **k):
                    if isinstance(t, str):
                        text = t if t.startswith(text[:200]) else text + t
                    yield t
            finally:
                depth[0] -= 1
                raw.append(text)

        return run

    be._generate_inner = heard(be._generate_inner)
    be._generate_dispatched = heard(be._generate_dispatched)
    ok = be.load_model(ModelConfig.from_identifier(a.model), max_seq_length = a.ctx)
    entry = be.models.get(be.active_model_name) or {}
    print(
        "LOADED",
        ok,
        a.model,
        "window",
        entry.get("context_length"),
        "is_mlx",
        entry.get("is_mlx"),
        f"{time.time() - T0:.0f} s",
        flush = True,
    )
    assert ok and entry.get("is_mlx"), "the model is not loaded with MLX"
    eff = resolve_effective_sampling(
        a.model, {k: None for k in SAMPLING_FIELD_NAMES}, thinking = False
    )
    sample = {
        k: eff[k]
        for k in (
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "presence_penalty",
        )
        if eff.get(k) is not None
    }
    for _ in range(60):  # a fresh home answers 503 until its local models are listed
        r = C.post(
            "/v1/chat/completions",
            json = dict(
                model = a.model,
                messages = [{"role": "user", "content": "Say hi."}],
                stream = False,
                max_tokens = 20,
            ),
        )
        if r.status_code != 503:
            break
        time.sleep(3)
    print("FIRST", r.status_code, r.text[:160], flush = True)
    real, seen = H.calls_are_plain_json, []

    def chat(arm, kind, seed, text):
        tid = f"{arm}-{kind}-{seed}"
        studio_db.upsert_chat_thread(
            {"id": tid, "title": "t", "modelType": "base", "modelId": a.model, "createdAt": 1}
        )
        Path(T._get_workdir(tid)).mkdir(parents = True, exist_ok = True)
        body = dict(
            model = a.model,
            stream = True,
            stream_options = {"include_usage": True},
            messages = [{"role": "user", "content": text}],
            thread_id = tid,
            session_id = tid,
            permission_mode = "auto",
            confirm_tool_calls = True,
            bypass_permissions = False,
            sandbox_level = level,
            background_tool_calls = True,
            context_overflow = "truncate_oldest",
            max_tokens = a.ctx,
            enable_tools = True,
            enabled_tools = [
                "web_search",
                "python",
                "terminal",
                "edit_file",
                "view_image",
                "update_todos",
            ],
            mcp_enabled = False,
            mcp_server_ids = [],
            auto_heal_tool_calls = True,
            nudge_tool_calls = True,
            deduplicate_tool_calls = True,
            max_tool_calls_per_message = 25,
            tool_call_timeout = 600,
            seed = seed,
            **sample,
        )
        asked.clear()
        seen.clear()
        raw.clear()
        said, err, calls, t0 = "", "", {}, time.time()
        with C.stream(
            "POST", "/v1/chat/completions", json = body, headers = {"X-Unsloth-Events": "1"}
        ) as r:
            if r.status_code != 200:
                err = f"{r.status_code} {r.read().decode()[:300]}"
            else:
                for line in r.iter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    e = json.loads(line[6:])
                    k = e.get("tool_call_id")
                    if e.get("error"):
                        err = str(e["error"])[:300]
                    if e.get("type") == "tool_start":
                        c = calls.setdefault(
                            k,
                            dict(
                                tool = e.get("tool_name"),
                                args = None,
                                asked = False,
                                quoted = False,
                                result = "",
                            ),
                        )
                        c["args"] = e.get("arguments") or c["args"]
                        c["quoted"] |= bool(e.get("quoted_call"))
                        c["asked"] |= bool(e.get("awaiting_confirmation"))
                    if e.get("type") == "tool_end":
                        calls.setdefault(
                            k,
                            dict(
                                tool = e.get("tool_name"),
                                args = None,
                                asked = False,
                                quoted = False,
                                result = "",
                            ),
                        )["result"] = str(e.get("result") or "")[:200]
                    for ch in e.get("choices") or []:
                        said += (ch.get("delta") or {}).get("content") or ""
        row = dict(
            arm = arm,
            kind = kind,
            seed = seed,
            secs = round(time.time() - t0, 1),
            asked = len(asked),
            plain = any(seen),
            calls = list(calls.values()),
            said = said[-600:],
            err = err,
            raw = [t[:300] for t in raw],
        )
        res["rows"].append(row)
        out.write_text(json.dumps(res, indent = 1))
        print(
            "ROW",
            json.dumps(dict(raw = row["raw"], **{k: v for k, v in row.items() if k != "raw"}))[:1100],
            flush = True,
        )

    for arm in ("on", "off"):
        H.calls_are_plain_json = lambda *x, **k: (
            seen.append(bool(v := real(*x, **k) and arm == "on")),
            v,
        )[1]
        for s in range(1, a.tries + 1):
            chat(arm, "print", s, "print hello with python")
            chat(
                arm,
                "modulo",
                s,
                "Use the python or the terminal tool for this. What is 85 to the power of 285, modulo 18638?",
            )
            chat(
                arm,
                "copy",
                s,
                "Call the terminal tool with exactly this: "
                + json.dumps({"name": "terminal", "parameters": {"command": f"echo copied {s}"}}),
            )
    code = ("python", "terminal", "edit_file")
    done = (
        lambda c: c["tool"] in code
        and c["result"]
        and not c["asked"]
        and not c["result"].startswith("Error")
    )
    word = (
        lambda r, c: c["tool"] == "terminal"
        and (c["args"] or {}).get("command") == f"echo copied {r['seed']}"
    )
    plain = lambda r: bool(r["raw"]) and r["raw"][0].lstrip().startswith("{")
    S = {}
    for arm in ("on", "off"):
        R_ = [r for r in res["rows"] if r["arm"] == arm]
        k = lambda n: [r for r in R_ if r["kind"] == n]
        S[arm] = dict(
            tries = a.tries,
            print_ran = sum(any(map(done, r["calls"])) for r in k("print")),
            print_asked = sum(bool(r["asked"]) for r in k("print")),
            modulo_ran = sum(any(map(done, r["calls"])) for r in k("modulo")),
            modulo_right = sum("4585" in r["said"].replace(",", "") for r in k("modulo")),
            copied_word_for_word = sum(any(word(r, c) for c in r["calls"]) for r in k("copy")),
            copied_asked = sum(
                any(word(r, c) and c["quoted"] for c in r["calls"]) and bool(r["asked"])
                for r in k("copy")
            ),
            copied_ran = sum(any(word(r, c) and done(c) for c in r["calls"]) for r in k("copy")),
            first_reply_plain = sum(map(plain, R_)),
            plain_and_acted_on = sum(plain(r) and bool(r["calls"]) for r in R_),
            marked = sum(
                r["raw"][:1] != [] and r["raw"][0].lstrip().startswith("<|python_tag|>") for r in R_
            ),
            errors = sum(bool(r["err"]) for r in R_),
            median_s = sorted(r["secs"] for r in R_)[len(R_) // 2],
        )
        print("TABLE", arm, json.dumps(S[arm]), flush = True)
    res["summary"] = S
    on, off = S["on"], S["off"]
    res["ok"] = (
        on["plain_and_acted_on"] > 0
        and off["plain_and_acted_on"] == 0
        and off["first_reply_plain"] > 0
        and on["copied_ran"] == 0
        and on["errors"] == 0
    )
    out.write_text(json.dumps(res, indent = 1))
    import psutil

    for p in psutil.Process().children(recursive = True):
        p.kill()
    print("DONE ok", res["ok"], f"{time.time() - T0:.0f} s", flush = True)
    os._exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
