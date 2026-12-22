"""Random-weight tiny copies of two public pipelines as a Hub cache (tokenizers from the Hub). argv: HUB"""

import hashlib, json, shutil, sys
from pathlib import Path
import torch, diffusers, transformers
from huggingface_hub import snapshot_download

hub = Path(sys.argv[1]).resolve()
cfg = json.loads((Path(__file__).parent / "tiny_cfg.json").read_text())
for repo, files in cfg.items():
    root = hub / ("models--" + repo.replace("/", "--"))
    sha = hashlib.sha1(repo.encode()).hexdigest()
    d = root / "snapshots" / sha
    shutil.rmtree(root, ignore_errors = True)
    d.mkdir(parents = True)
    (root / "refs").mkdir()
    (root / "blobs").mkdir()
    (root / "refs" / "main").write_text(sha)
    for f, c in files.items():
        (d / f).parent.mkdir(exist_ok = True)
        (d / f).write_text(json.dumps(c, indent = 1))
    tok = snapshot_download(
        repo, allow_patterns = ["tokenizer/*"], cache_dir = str(hub.parent / "tokcache")
    )
    shutil.copytree(Path(tok) / "tokenizer", d / "tokenizer", symlinks = False)
    for sub in ("transformer", "vae", "text_encoder"):
        c = dict(files[f"{sub}/config.json"])
        torch.manual_seed(0)
        if sub == "text_encoder":
            cls = getattr(transformers, c["architectures"][0])
            m = cls._from_config(cls.config_class.from_dict(c))
        else:
            m = getattr(diffusers, c["_class_name"]).from_config(
                {k: v for k, v in c.items() if not k.startswith("_")}
            )
        g = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for p in m.parameters():
                if p.ndim >= 2 and not torch.any(p != 0):
                    p.copy_(torch.randn(p.shape, generator = g) * 0.02)
        m.to(torch.bfloat16).save_pretrained(str(d / sub), safe_serialization = True)
    print(
        "TINY",
        repo,
        sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) >> 20,
        "MiB",
        flush = True,
    )
