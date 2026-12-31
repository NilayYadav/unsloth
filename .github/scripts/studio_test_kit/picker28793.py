from pathlib import Path
import os, json, sys, subprocess


def fixture(root):
    import gguf, numpy as np

    repo = Path(root) / "models--demo--Tiny-Llama-GGUF"
    path = repo / "snapshots" / ("a" * 40) / "Tiny-Llama-Q8_0.gguf"
    path.parent.mkdir(exist_ok = True, parents = True)
    (repo / "refs").mkdir(exist_ok = True)
    (repo / "refs/main").write_text("a" * 40)
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_name("Tiny Llama")
    w.add_context_length(32768)
    w.add_embedding_length(128)
    w.add_feed_forward_length(256)
    w.add_block_count(2)
    w.add_head_count(4)
    w.add_head_count_kv(4)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_dimension_count(32)
    w.add_tokenizer_model("llama")
    tokens = (
        ["<unk>", "<s>", "</s>"]
        + [f"<0x{i:02X}>" for i in range(256)]
        + ["▁"]
        + [chr(i) for i in range(33, 127)]
    )
    w.add_token_list(tokens)
    w.add_token_scores([0.0] * len(tokens))
    w.add_token_types([2, 3, 3] + [6] * 256 + [1] * 95)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_chat_template(
        "{% for m in messages %}{{ m['role'] + ': ' + m['content'] + '\\n' }}{% endfor %}"
    )
    rng = np.random.default_rng(28793)

    def tensor(
        name,
        rows,
        cols = 128,
    ):
        x = (rng.standard_normal((rows, cols)) * 0.02).astype(np.float32)
        q = gguf.GGMLQuantizationType.Q8_0
        w.add_tensor(name + ".weight", gguf.quantize(x, q), raw_dtype = q)

    tensor("token_embd", len(tokens))
    tensor("output", len(tokens))
    one = np.ones(128, np.float32)
    w.add_tensor("output_norm.weight", one)
    for i in range(2):
        prefix = f"blk.{i}."
        for key in ("attn_norm", "ffn_norm"):
            w.add_tensor(prefix + key + ".weight", one)
        for key in ("attn_q", "attn_k", "attn_v", "attn_output"):
            tensor(prefix + key, 128)
        for key in ("ffn_gate", "ffn_up"):
            tensor(prefix + key, 256)
        tensor(prefix + "ffn_down", 128, 256)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path.absolute()


def load(base, token, path):
    import urllib.request, urllib.error

    def call(
        method,
        url,
        data = None,
    ):
        req = urllib.request.Request(
            base + url,
            json.dumps(data).encode() if data else None,
            {"Content-Type": "application/json", "Authorization": "Bearer " + token},
            method = method,
        )
        try:
            with urllib.request.urlopen(req, timeout = 360) as r:
                return json.load(r)
        except urllib.error.HTTPError as ex:
            print(ex.code, ex.read().decode()[:500])
            raise

    key = "demo/Tiny-Llama-GGUF:Q8_0"
    saved = call(
        "PUT",
        "/api/settings/openai-auto-switch/overrides",
        {"model_id": key, "custom_context_length": 8192},
    )
    print("saved", saved["overrides"].get(key), flush = True)
    resp = call(
        "POST",
        "/api/inference/load",
        {
            "model_path": str(path),
            "use_saved_settings": True,
            "require_idle": True,
            "n_parallel": 1,
        },
    )
    state = call("GET", "/api/inference/status")
    if os.environ.get("PICKER_GPU"):
        print(
            "Offloaded layers",
            state.get("offloaded_layers"),
            "of",
            state.get("offload_total_layers"),
            flush = True,
        )
        assert (state.get("offloaded_layers") or resp.get("offloaded_layers") or 0) > 0
    print(
        "context",
        resp.get("context_length"),
        state.get("context_length"),
        "native",
        state.get("native_context_length"),
        flush = True,
    )
    return state.get("context_length") or resp["context_length"]


async def capture(session, out_dir, label, path):
    from studio_test_kit.auth import seed_init_script
    from studio_test_kit.ui import open_chat
    import re

    ctx = load(session.base_url, session.access_token, path)
    assert ctx == (32768 if label == "BEFORE" else 8192), (label, ctx)
    async with open_chat(
        session.base_url, init_scripts = [seed_init_script(session, [], False)]
    ) as sp:
        p = sp.page
        pattern = r"32\.8[kK]|32,768" if ctx == 32768 else r"8\.2[kK]|8,192"
        mark = p.get_by_text(re.compile(pattern)).filter(visible = True).first
        try:
            await mark.wait_for(timeout = 20000)
        finally:
            await sp.screenshot(out_dir / "full.png", full_page = False)
            print((await p.locator("body").inner_text())[:650])
        await p.get_by_text("Tiny-Llama-GGUF", exact = True).first.wait_for()
        await mark.hover()
        await p.wait_for_timeout(1200)
        await sp.screenshot(out_dir / "hover.png", full_page = False)
        dest = out_dir / "context.png"
        await p.screenshot(path = str(dest), clip = dict(x = 925, y = 0, width = 515, height = 460))
        return [dest], {"context": ctx}


if __name__ == "__main__" and sys.argv[1:]:
    print(fixture(sys.argv[1]))

if __name__ == "__main__" and "PW_ART_DIR" in os.environ:
    import asyncio

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from studio_test_kit.auth import login

    subprocess.check_call([sys.executable, "-m", "pip", "install", "gguf", "numpy"])
    path = fixture(Path.home() / ".cache" / "huggingface" / "hub")
    session = asyncio.run(login(os.environ["BASE_URL"], "unsloth", os.environ["STUDIO_PW"]))
    out = Path(os.environ["PW_ART_DIR"])
    out.mkdir(parents = True, exist_ok = True)
    asyncio.run(capture(session, out, "AFTER", path))
