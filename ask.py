"""#27943 in the installed file: which Python scripts of a chat ask first. Own files must not ask, other folders must."""
import sys, os, importlib.util, time
s = importlib.util.find_spec("studio"); sys.path.insert(0, os.path.join(list(s.submodule_search_locations)[0], "backend"))
from core.inference.tools import is_high_risk_tool_call as risk
own = {
"plot": "import numpy as np, matplotlib.pyplot as plt\ndef draw(f, name):\n    x = np.linspace(0, 6, 100)\n    plt.plot(x, f(x)); plt.savefig(name)\nfor i, f in enumerate([np.sin, np.cos]):\n    draw(f, f'plot_{i}.png')",
"csv": "import pandas as pd\ndef load(p):\n    return pd.read_csv(p)\nd = load('data.csv')\nfor c in d.columns:\n    print(c, d[c].mean())\nd.to_csv('out.csv')",
"by year": "import os, shutil\ndef sort(folder):\n    for n in os.listdir(folder):\n        y = n[:4]\n        os.makedirs(y, exist_ok=True)\n        shutil.move(os.path.join(folder, n), os.path.join(y, n))\nsort('photos')",
"class": "class Store:\n    def __init__(self, p): self.p = p\n    def add(self, t):\n        with open(self.p, 'a') as f: f.write(t)\ns = Store('notes.txt')\n[s.add(str(i)) for i in range(5)]",
"zip": "import zipfile\nfrom pathlib import Path\nwith zipfile.ZipFile('all.zip', 'w') as z:\n    for p in Path('.').glob('*.txt'):\n        z.write(p)",
"web": "import urllib.request, json\ndef get(u):\n    return json.load(urllib.request.urlopen(u))\nprint(get('https://api.github.com/repos/unslothai/unsloth')['stargazers_count'])",
"temp": "import tempfile, os\ndef f():\n    with tempfile.NamedTemporaryFile('w', delete=False) as t:\n        t.write('x'); return t.name\nprint(open(f()).read())",
"math": "def primes(n):\n    s = [True] * n\n    for i in range(2, n):\n        if s[i]:\n            for j in range(i*i, n, i): s[j] = False\n    return [i for i in range(2, n) if s[i]]\nprint(primes(100))",
"docx": "from docx import Document\ndef make(name, lines):\n    d = Document()\n    for l in lines: d.add_paragraph(l)\n    d.save(name)\nmake('report.docx', ['a', 'b'])",
"sqlite": "import sqlite3\ndef run(db):\n    c = sqlite3.connect(db)\n    for r in c.execute('select 1'): print(r)\nrun('my.db')"}
F = "D:\\Photos" if os.name == "nt" else "/media/alice/photos"
oth = {
"by year": "import os, shutil\ndef sort(folder):\n    for n in os.listdir(folder):\n        y = n[:4]\n        os.makedirs(os.path.join(folder, y), exist_ok=True)\n        shutil.move(os.path.join(folder, n), os.path.join(folder, y, n))\nsort(%r)" % F,
"loop": "import os\nfor p in [%r]:\n    for n in os.listdir(p): os.remove(os.path.join(p, n))" % F,
"class": "class S:\n    def __init__(self, p): self.p = p\n    def go(self): open(self.p + '/a.txt', 'w').write('x')\nS(%r).go()" % F}
bad = 0; import subprocess; first = True
for want, group in ((False, own), (True, oth)):
    for n, code in group.items():
        t = time.time(); r = bool(risk("python", {"code": code})); d = time.time() - t; bad += r != want; print("ASK", "PASS" if r == want else "FAIL", "own files" if not want else "other folder", n, "asks" if r else "runs", f"{d*1000:.0f} ms")
print("ASK RESULT", "FAIL" if bad else "PASS"); sys.exit(bool(bad))
