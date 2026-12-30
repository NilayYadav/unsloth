"""Saved chats of llama-server and the page file on a Windows runner: without the variable, with a tight drive, and with a small VHD that fills up."""
import ctypes, json, os, re, shutil, subprocess, sys, time, urllib.request

EXE, MODEL = (os.path.abspath(x) for x in sys.argv[1:3])
M = 1 << 20
k32 = ctypes.WinDLL("kernel32", use_last_error = True)
k32.VirtualAlloc.restype = ctypes.c_void_p; k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]


class MS(ctypes.Structure):
    _fields_ = [("n", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [(x, ctypes.c_ulonglong) for x in ("tp", "ap", "tpf", "apf", "tv", "av", "ave")]


def mem():
    s = MS(); s.n = ctypes.sizeof(s); k32.GlobalMemoryStatusEx(ctypes.byref(s)); return dict(limit = s.tpf // M, left = s.apf // M, ram = s.ap // M)


held = []


def balloon(want_left):
    """Reserves or frees memory (never touched) until this much commit is left."""
    for _ in range(4000):
        d = mem()["left"] - want_left
        if d > 48:
            p = k32.VirtualAlloc(None, 32 * M, 0x3000, 4)
            if not p: time.sleep(0.2); continue
            held.append(p)
        elif d < -16 and held:
            k32.VirtualFree(held.pop(), 0, 0x8000)
        else:
            return mem()["left"]
    return mem()["left"]


def drop():
    while held: k32.VirtualFree(held.pop(), 0, 0x8000)


def files():
    o = {}
    for d in "CDE":
        try: o[d] = os.stat(d + ":\\pagefile.sys").st_size // M
        except OSError: pass
    return o


def server(env, name):
    log = open(name + ".log", "w")
    env = {**env, **({"LLAMA_SERVER_PAGEFILE_AHEAD_MIB": str(AHEAD)} if AHEAD and "LLAMA_SERVER_PAGEFILE_DRIVES" in env else {})}
    e = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_SERVER_PAGEFILE", "LLAMA_SERVER_RAM"))}
    p = subprocess.Popen([EXE, "-m", MODEL, "-c", "8192", "--parallel", "1", "--cache-ram", "8192", "--port", "18077", "-lv", "4", "--ctx-checkpoints", "0"], stdout = log, stderr = log, env = {**e, **env})
    for _ in range(120):
        try: urllib.request.urlopen("http://127.0.0.1:18077/health", timeout = 2); return p, name + ".log"
        except Exception: time.sleep(1)
    raise SystemExit("no server: " + open(name + ".log", errors = "replace").read()[-3000:])


def chat(seed, n = 3500):
    prompt = [(seed * 7919 + i * 31) % 40000 + 100 for i in range(n)]
    r = urllib.request.Request("http://127.0.0.1:18077/completion", json.dumps(dict(prompt = prompt, n_predict = 6, temperature = 0, cache_prompt = True)).encode(), {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(r, timeout = 600)); return d["content"], d["timings"]["prompt_n"]


def look(log):
    t = open(log, errors = "replace").read()
    return dict(states = [int(x) for x in re.findall(r"cache state: (\d+) prompts", t)][-1:], dropped = len(re.findall(r"short of free space: dropped", t)), skipped = len(re.findall(r"not cached: the drive", t)),
                ram = len(re.findall(r"system is short of RAM", t)), bad = len(re.findall(r"is not in the form", t)))


AHEAD = 1024 if sys.getwindowsversion().build >= 26100 else 0
NEAR = lambda: (AHEAD or mem()["limit"] // 10) + 180


def arm(name, env, seeds, left = None):
    p, log = server(env, name); out = []
    try:
        balloon(left or NEAR()); m0, f0 = mem(), files()
        for s in seeds: out.append(chat(s))
        time.sleep(2); m1, f1 = mem(), files()
        back = chat(seeds[-2])[1]  # the chat before the last one is cached
    finally:
        p.kill(); p.wait(); drop()
    r = dict(arm = name, limit = (m0["limit"], m1["limit"]), left = (m0["left"], m1["left"]), page_files = (f0, f1), back_reads = back, **look(log))
    print("ARM", json.dumps(r), flush = True)
    if r["ram"]: print([l for l in open(log, errors = "replace") if "short of" in l][:3])
    time.sleep(45)  # Windows makes the page file smaller again
    return r, [x[0] for x in out]


def free(d): return shutil.disk_usage(d).free // M


print("start", mem(), files(), {d: free(d + ":\\") for d in "CD" if os.path.exists(d + ":\\")}, flush = True)
ok = {}
S = list(range(1, 33 if AHEAD else 13))  # Server 2025 grows the page file only at about 260 MiB left
drives = ";".join(f"{d}:\\={{{d}}}" for d in (files() or {"C": 0}))
tight = lambda: ";".join(f"{d}:\\={free(d + chr(58) + chr(92)) + 4096}" for d in (files() or {"C": 0}))
wide = ";".join(f"{d}:\\=1024" for d in (files() or {"C": 0}))
base, t0 = arm("without", {}, S)
room, t1 = arm("room", {"LLAMA_SERVER_PAGEFILE_DRIVES": wide}, S)
full, t2 = arm("tight", {"LLAMA_SERVER_PAGEFILE_DRIVES": tight()}, S)
off, t3 = arm("guard0", {"LLAMA_SERVER_PAGEFILE_DRIVES": tight(), "LLAMA_SERVER_RAM_GUARD": "0"}, S)
grow = lambda r: r["limit"][1] - r["limit"][0]
ok["the page file grows without the variable"] = grow(base) > 500
ok["and with room on the drive"] = grow(room) > 500 and room["dropped"] == 0 and room["states"] == base["states"]
ok["it does not grow with a tight drive"] = grow(full) < 100 and full["dropped"] + full["skipped"] > 0
ok["the chat before the last one is still there"] = full["back_reads"] < 100
ok["LLAMA_SERVER_RAM_GUARD=0 turns it off"] = off["dropped"] + off["skipped"] == 0 and grow(off) > 500
ok["same replies"] = t0 == t1 == t2 == t3

# a drive of 4 GB: chats are saved, another program fills it, chats give way, the space comes back, chats are saved again
vhd = os.path.abspath("small.vhdx")
open("dp.txt", "w").write(f'create vdisk file="{vhd}" maximum=4096 type=expandable\nselect vdisk file="{vhd}"\nattach vdisk\ncreate partition primary\nformat fs=ntfs quick label=small\nassign letter=R\n')
print(subprocess.run(["diskpart", "/s", "dp.txt"], capture_output = True, text = True).stdout[-400:], flush = True)
time.sleep(3); print("R: free", free("R:\\"))
p, log = server({"LLAMA_SERVER_PAGEFILE_DRIVES": "R:\\=1024"}, "vhd"); steps = []
try:
    def step(name, seeds):
        balloon(NEAR()); a = mem()["limit"]; b = look(log)
        for s in seeds: chat(s)
        c = look(log); steps.append(dict(step = name, free = free("R:\\"), growth = mem()["limit"] - a, dropped = c["dropped"] - b["dropped"], skipped = c["skipped"] - b["skipped"], states = c["states"]))
        print("VHD", json.dumps(steps[-1]), flush = True)
    step("room", range(21, 26))
    subprocess.run(["fsutil", "file", "createnew", "R:\\fill.bin", str((free("R:\\") - 700) * M)], check = True)
    step("filled", range(31, 37))
    os.remove("R:\\fill.bin"); time.sleep(2)
    step("free again", range(41, 46))
finally:
    p.kill(); p.wait(); drop()
a, b, c = steps
ok["small drive: room"] = a["dropped"] + a["skipped"] == 0
ok["small drive: filled"] = b["dropped"] + b["skipped"] > 0 and b["growth"] < 100
ok["small drive: free again"] = c["dropped"] + c["skipped"] == 0
for l in [l.strip() for l in open(log, errors = "replace") if "short of" in l][:4]: print(l[-260:])
for q, v in ok.items(): print("PASS" if v else "FAIL", q)
sys.exit(0 if all(ok.values()) else 1)
