"""m1.py NEW OLD : macOS arm64 packages of two PUBLIC releases on a virtual M1. Start test, Metal ops against the CPU, equal texts. Verdict in out/result.json, exit 0 only if all is green.
A hosted M1 has only a virtual GPU ("Apple Paravirtual device") that runs none of the op cases: that is NOT RUN, no failure, if the old package runs none either. An op test is red only if a case really failed, the program broke off, or the
old package runs cases that the new one does not."""
import json, os, re, subprocess, sys, time, urllib.request, glob, hashlib, shutil
NEW, OLD = sys.argv[1:3]; R = "https://github.com/unslothai/llama.cpp/releases/download/"; os.makedirs("out", exist_ok=True); res = {"new": NEW, "old": OLD}; bad = []
SW = ("GGML_METAL_FA_GQA_MATRIX", "GGML_METAL_TENSOR_NARROW")
ARMS = {"default": {}, "both1": {s: "1" for s in SW}, "both0": {s: "0" for s in SW}}
def sh(c, **k): print("+", c, flush=True); return subprocess.run(c, shell=True, text=True, **k)
def curl(u, p):
    if sh(f"curl -fsSL --retry 10 --retry-delay 20 --retry-all-errors -o {p} '{u}'").returncode: sys.exit("download failed: " + u)
def judge_ops(x, rc):
    """(state, cases passed, cases run, failed lines, device) of one test-backend-ops log"""
    x = re.sub(r"\x1b\[[0-9;]*m", "", x); m = re.findall(r"(\d+)/(\d+) tests passed", x); d = re.search(r"GPU name:\s+(.+)|picking default device: (.+)", x); d = next((g for g in d.groups() if g), "") if d else ""
    fail = [y.strip() for y in x.splitlines() if "FAIL" in y and not re.fullmatch(r"\s*(Backend \S+: )?FAIL\s*", y)]; ok, n = (int(m[0][0]), int(m[0][1])) if m else (0, 0)
    if fail or (m and ok != n): s = "FAIL"
    elif not m: s = "FAIL"                                             # broke off before the summary, or timed out
    elif n == 0: s = "NOT RUN" if "aravirtual" in d else "FAIL"          # a real GPU has to run them
    else: s = "PASS" if rc == 0 else "FAIL"
    return s, ok, n, fail, d.strip()
def env(e): return {**{k: v for k, v in os.environ.items() if k not in SW}, **e}
for t in (NEW, OLD):
    f = f"llama-{t}-bin-macos-arm64.tar.gz"; curl(R + f"{t}/{f}", f); curl(R + f"{t}/llama-prebuilt-sha256.json", f"sha-{t}.json"); h = hashlib.sha256(open(f, "rb").read()).hexdigest()
    res[f"sha256 {t}"] = h; h in open(f"sha-{t}.json").read() or bad.append(f"checksum of {t}")
    os.makedirs(t, exist_ok=True); sh(f"tar -xzf {f} -C {t} --strip-components=1", check=True)
    v = sh(f"./{t}/llama-server --version", capture_output=True); res[f"version {t}"] = (v.stdout + v.stderr).strip()[-300:]; v.returncode and bad.append(f"start of {t}")
# ---- ops: the test program from the public source of NEW, run with the libraries of the package
if not os.environ.get("NO_OPS"):
    curl(R + f"{NEW}/llama.cpp-source-{NEW}.tar.gz", "src.tgz"); os.makedirs("src", exist_ok=True); sh("tar -xzf src.tgz -C src --strip-components=1", check=True); t0 = time.time()
    b = sh("cmake -S src -B b -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF > out/cfg.log 2>&1 && cmake --build b -j 4 --target test-backend-ops > out/build.log 2>&1")
    p = next(iter(glob.glob("b/bin/test-backend-ops") + glob.glob("b/**/test-backend-ops", recursive=True)), None); res["build_s"] = round(time.time() - t0)
    if b.returncode or not p: bad.append("test program not built"); sh("tail -30 out/build.log out/cfg.log")
    else:
        q = f"{NEW}/test-backend-ops"; shutil.copy(p, q)
        for r in re.findall(r"cmd LC_RPATH\n.*?\n\s+path (\S+)", sh(f"otool -l {q}", capture_output=True).stdout): sh(f"install_name_tool -delete_rpath '{r}' {q}")
        sh(f"install_name_tool -add_rpath @loader_path {q}; codesign -f -s - {q}"); ops = {}
        o = f"{OLD}/test-backend-ops"; shutil.copy(q, o)   # the same program with the libraries of the old package
        for arm, d, e in [("old", OLD, {})] + [(k, NEW, v) for k, v in ARMS.items()]:
            for op in ("FLASH_ATTN_EXT", "MUL_MAT", "MUL_MAT_ID"):
                l = f"out/ops_{arm}_{op}.log"; t0 = time.time()
                try: rc = subprocess.run(f"./{d}/test-backend-ops test -b MTL0 -o {op} > {l} 2>&1", shell=True, env=env(e), timeout=1500).returncode
                except subprocess.TimeoutExpired: rc = "timeout"
                x = open(l, errors="replace").read(); s, ok, n, fail, dev = judge_ops(x, rc)
                if arm != "old" and s == "NOT RUN" and ops[f"old {op}"]["run"]: s = "FAIL"   # the old package runs them: the new one has to
                ops[f"{arm} {op}"] = {"state": s, "rc": rc, "passed": ok, "run": n, "not_supported": x.count("not supported"), "fail": len(fail), "first": fail[:5], "device": dev, "s": round(time.time() - t0), "gqa_matrix_line": "GGML_METAL_FA_GQA_MATRIX engaged" in x}; print(arm, op, ops[f"{arm} {op}"], flush=True)
                if s == "FAIL" and arm != "old": bad.append(f"ops {arm} {op}")
        res["not_run"] = [k for k, v in ops.items() if v["state"] == "NOT RUN"]
        res["ops"] = ops
# ---- texts: greedy, all layers on the GPU
MODELS = {"qwen3-0.6b": "unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf", "gemma3-270m": "unsloth/gemma-3-270m-it-GGUF/resolve/main/gemma-3-270m-it-Q8_0.gguf", "qwen3.5-0.8b": "unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf"}
text = open("prompt.txt").read(); PROMPTS = {"short": "List the first ten prime numbers and explain in two sentences why 1 is not among them.", "long": text[:9000] + "\n\nSummarise the text above in five sentences."}
def post(port, path, d, t=600): return json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(d).encode(), {"Content-Type": "application/json"}), timeout=t).read())
port = 18100
def ask(tag, m, e, name):
    global port; port += 1; log = f"out/srv_{name}.log"
    with open(log, "w") as f: p = subprocess.Popen([f"./{tag}/llama-server", "-m", m, "-ngl", "99", "-c", "4096", "-np", "1", "--port", str(port), "--no-warmup"], stdout=f, stderr=f, env=env(e))
    try:
        for _ in range(180):
            try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3); break
            except Exception: time.sleep(1)
            if p.poll() is not None: raise RuntimeError(f"server ended with {p.returncode}")
        o = {}
        for k, x in PROMPTS.items():
            r = post(port, "/completion", {"prompt": x, "n_predict": 96, "temperature": 0, "seed": 1, "cache_prompt": False, "n_probs": 3, "return_tokens": True}); o[k] = {"tokens": r["tokens"], "text": r["content"], "n_prompt": r["timings"]["prompt_n"], "first": [c.get("top_logprobs", [])[:3] for c in r.get("completion_probabilities", [])[:1]]}
        return o, "Metal" in open(log, errors="replace").read() or "MTL0" in open(log, errors="replace").read()
    finally: p.terminate(); p.wait(30)
T = {}
for m, u in MODELS.items():
    curl("https://huggingface.co/" + u, m + ".gguf"); a = {}
    for arm, tag, e in [("old", OLD, {}), ("old2", OLD, {})] + [(f"new_{k}", NEW, v) for k, v in ARMS.items()]:
        try: a[arm], gpu = ask(tag, m + ".gguf", e, f"{m}_{arm}"); gpu or bad.append(f"{m} {arm}: not on Metal")
        except Exception as x: a[arm] = None; bad.append(f"{m} {arm}: {x}")
    row = {}
    for k in PROMPTS:
        o = a["old"] and a["old"][k]["tokens"]; same = {arm: bool(v and o and v[k]["tokens"] == o) for arm, v in a.items()}; at = {arm: next((i for i, (x, y) in enumerate(zip(o, v[k]["tokens"])) if x != y), None) for arm, v in a.items() if v and o and not same[arm]}
        row[k] = {"same_as_old": same, "first_difference_at": at, "n_prompt": a["old"] and a["old"][k]["n_prompt"], "n": o and len(o)}
        if not o or len(o) < 8: bad.append(f"{m} {k}: too few tokens, no verdict")
        if not same["old2"]: row[k]["note"] = "the old release differs from itself, no verdict"
        else: bad += [f"{m} {k}: {arm} differs" for arm in ARMS_NEW if not same[arm]] if (ARMS_NEW := [f"new_{x}" for x in ARMS]) else []
    T[m] = row; json.dump(a, open(f"out/texts_{m}.json", "w"), indent=1); print(m, json.dumps(row), flush=True)
res["texts"] = T; res["bad"] = bad; res["verdict"] = "FAIL" if bad else "PASS, op tests NOT RUN (%s)" % sorted({v["device"] for v in res.get("ops", {}).values()}) if res.get("not_run") else "PASS"; json.dump(res, open("out/result.json", "w"), indent=1); print("VERDICT", res["verdict"], bad); sys.exit(bool(bad))
