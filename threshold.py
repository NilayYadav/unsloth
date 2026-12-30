"""At how much free commit does Windows make its page file larger, and by how much? Reserves memory in small steps and reads the limit and the file."""
import json, os, re, sys, time
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "row1305_drive.py")).read()
exec(src[:src.index("def server(")].replace("EXE, MODEL = (os.path.abspath(x) for x in sys.argv[1:3])", ""))
import winreg
k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management")
print("windows", sys.getwindowsversion()[:3], "paging", winreg.QueryValueEx(k, "PagingFiles")[0], "start", mem(), files(), flush = True)
for step, wait in ((16, 1.0), (64, 0.3)):
    last = (mem()["limit"], files()); jumps = []; t0 = time.time(); prev = mem()["left"]; rows = []
    while len(jumps) < 3 and time.time() - t0 < 420:
        m = mem(); s = step if m["left"] < 2600 else 256
        p = k32.VirtualAlloc(None, s * M, 0x3000, 4)
        if not p: print("REFUSED at", m, flush = True); time.sleep(1); continue
        held.append(p); time.sleep(wait if m["left"] < 2600 else 0.02)
        now = (mem()["limit"], files())
        if now[1] != last[1]: print("FILE", step, "left before", m["left"], "file", last[1], "->", now[1], "limit", last[0], "->", now[0], "left now", mem()["left"], flush = True)
        if now[0] != last[0]: jumps.append(m["left"]); print("LIMIT", step, "left before", m["left"], "limit", last[0], "->", now[0], flush = True)
        last = now
    print("JUMPS", step, jumps, flush = True); drop(); time.sleep(60); print("after a minute", mem(), files(), flush = True)
