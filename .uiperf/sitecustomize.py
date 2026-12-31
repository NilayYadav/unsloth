# Measurement only: counts database opens and write locks, fills the API monitor, plays a training download when asked.
import mmap, os, struct, sys, threading, time
if os.environ.get("IDLE_COUNT") and any("run.py" in a for a in sys.orig_argv):
    import sqlite3
    f = open(os.environ["IDLE_COUNT"], "r+b"); m = mmap.mmap(f.fileno(), 32); L = threading.Lock(); C = [0, 0, 0]
    def add(i):
        with L: C[i] += 1; m[:24] = struct.pack("<3q", *C)
    real = sqlite3.connect; trace = bool(os.environ.get("IDLE_TRACE"))
    def seen(sql):
        s = sql.lstrip()[:16].upper()
        if s.startswith("BEGIN IMMEDIATE"): add(1)
        add(2)
    def connect(*a, **k):
        add(0); c = real(*a, **k)
        if trace: c.set_trace_callback(seen)
        return c
    sqlite3.connect = connect; sqlite3.dbapi2.connect = connect
    def play():
        flag = os.environ["IDLE_COUNT"] + ".train"; done = False; key = None
        class S:
            def status(self): return {}
        s = S(); n = 0
        while True:
            time.sleep(0.02)
            am = sys.modules.get("core.inference.api_monitor"); td = sys.modules.get("hub.services.training_downloads"); mon = getattr(am, "api_monitor", None)
            if mon is not None and not done and os.path.exists(os.environ["IDLE_COUNT"] + ".rows"):
                done = True
                for i in range(50): e = mon.start(endpoint="/v1/chat/completions", method="POST", model="unsloth/Tiny-Qwen3-GGUF", prompt=f"question {i} " * 60, subject="unsloth"); mon.append_reply(e, f"an answer {i} " * 80); mon.finish(e)
            if os.path.exists(flag) and key is None:
                import hub.services.training_downloads as td
                n += 1; key = td.claim(s, f"{n:032x}", "unsloth/FLUX.1-dev"); open(flag + ".at", "w").write(repr(time.time()))
            elif key is not None and not os.path.exists(flag): td.settle(key); key = None
    threading.Thread(target=play, daemon=True).start()
