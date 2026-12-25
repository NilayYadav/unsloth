"""switch_run.py BINARY URL_A URL_B OUT [PROMPT]: the terminal program with two local servers and no window in the config: a turn on A, change to B in /model, a turn on B. Prints what each request says about the window."""
import http.client, json, os, re, sys, tempfile, threading, time, pexpect, pyte
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
binary, A, B, out = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]; ask = sys.argv[5] if len(sys.argv) > 5 else "Say hi."; os.makedirs(out, exist_ok=True)
log = []; busy = [0]
def proxy(name, url):
    P = int(url.rsplit(":", 1)[1])
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(s, *x): pass
        def go(s, data=None):
            c = http.client.HTTPConnection("127.0.0.1", P, timeout=2400); e = {"server": name, "path": s.path, "t": round(time.time() - T0, 1)}; log.append(e); busy[0] += 1
            try:
                if data: e["body"] = json.loads(data)
                c.request(s.command, s.path, data, {"Content-Type": "application/json"}); u = c.getresponse(); e["http"] = u.status; s.send_response(u.status); s.send_header("Content-Type", u.getheader("Content-Type", "application/json")); s.send_header("Connection", "close"); s.end_headers(); e["reply"] = ""
                for line in u: s.wfile.write(line); s.wfile.flush(); e["reply"] += line.decode("utf-8", "replace")
            except OSError as x: e["error"] = repr(x)[:200]
            finally: busy[0] -= 1; s.close_connection = True; c.close()
        def do_GET(s): s.go()
        def do_POST(s): s.go(s.rfile.read(int(s.headers["Content-Length"])))
    class S(ThreadingHTTPServer): daemon_threads = True
    v = S(("127.0.0.1", 0), H); threading.Thread(target=v.serve_forever, daemon=True).start(); return v.server_port
T0 = time.time(); a, b = proxy("A", A), proxy("B", B)
r = tempfile.mkdtemp(prefix="sw_"); d, ag = r + "/project", r + "/agent"; os.makedirs(d); os.makedirs(ag)
if len(sys.argv) > 6: sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import mtasks; ask = mtasks.make(sys.argv[6], d, 1)
P = lambda n, p, k: {"name": n, "baseUrl": f"http://127.0.0.1:{p}/v1", "api": "openai-chat-completions", "auth": "none", "models": {k: {"name": k, "input": ["text"], "reasoning": False, "bodyParams": {"chat_template_kwargs": {"enable_thinking": False}, "seed": 1, "temperature": 0.7, "top_p": 0.8, "top_k": 20}}}}
json.dump({"defaultProvider": "alpha", "defaultModel": "first"}, open(ag + "/settings.json", "w")); json.dump({"providers": {"alpha": P("Alpha", a, "first"), "beta": P("Beta", b, "second")}}, open(ag + "/models.json", "w"))
env = {"HOME": r, "PATH": os.environ["PATH"], "TERM": "xterm-256color", "LANG": "C.UTF-8", "MIMIR_CODING_AGENT_DIR": ag, "MIMIR_MODELS_PATH": ag + "/none.json", "MIMIR_DISABLE_MODELS_FETCH": "1", "NO_PROXY": "127.0.0.1"}
t = pexpect.spawn(binary, ["--no-approve"], cwd=d, env=env, dimensions=(40, 120), encoding="utf-8", codec_errors="replace"); scr = pyte.Screen(120, 40); st = pyte.Stream(scr)
def pump(s):
    e = time.time() + s
    while time.time() < e:
        try: st.feed(t.read_nonblocking(65536, 0.1))
        except pexpect.TIMEOUT: pass
        except pexpect.EOF: return
def shot(n): print(f"--- screen {n}\n" + "\n".join(l.rstrip() for l in scr.display if l.strip()), flush=True) if os.environ.get("SHOW") else None
def turn(text, name, limit):
    n = sum(e["server"] == name and "body" in e for e in log); t.send(text); pump(0.5); t.send("\r"); t1 = time.time(); quiet = 0
    while time.time() - t1 < limit and quiet < 4:
        pump(0.5); quiet = 0 if busy[0] or sum(e["server"] == name and "body" in e for e in log) == n else quiet + 0.5
    shot("after " + text[:20])
pump(4); shot("start"); turn("Say hi.", "A", 600); n = len(log)
t.send("/model"); pump(1); t.send("\r"); pump(3); shot("dialog"); t.send("second"); pump(1.5); shot("search"); t.send("\r"); pump(4); shot("chosen")
turn(ask, "B", 2400); t.close(force=True)
for e in log:
    if "body" not in e: print(e["t"], e["server"], "GET", e["path"], e.get("http"), (e.get("reply") or "")[:60].replace("\n", " ")); continue
    x = json.dumps(e["body"], ensure_ascii=False); u = re.findall(r'"prompt_tokens":(\d+)', e.get("reply") or ""); print(e["t"], e["server"], e["body"].get("model"), "tools" if e["body"].get("tools") else "no tools", "messages", len(e["body"]["messages"]), "http", e.get("http"), "prompt", u[-1:], "max_tokens", e["body"].get("max_tokens"), sorted(set(re.findall(r"of the (\d+)-token window", x))), (e.get("reply") or "")[:160] if e.get("http") != 200 else "")
json.dump(log, open(out + "/switch.json", "w"))
