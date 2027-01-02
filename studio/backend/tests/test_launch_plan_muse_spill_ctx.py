# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _TESTS_DIR.parent
for _p in (str(_BACKEND_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402
from utils.hardware import nvidia  # noqa: E402

NAME = "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
SWITCH = "UNSLOTH_MUSE_SPILL_CTX"


def _ctx(
    monkeypatch,
    platform = "win32",
    name = NAME,
    cards = ((0, 11182),),
    ram = 53739,
    ram_total = 64636,
    commit = 60000,
    cuda_free = None,
    sms = 46,
    **kw,
):
    monkeypatch.setattr(lc.sys, "platform", platform)
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: ram)
    )
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_host_memory_capacity_mib", staticmethod(lambda: ram_total)
    )
    monkeypatch.setattr(lc, "_windows_host_commit_headroom_mib", lambda: commit)
    monkeypatch.setattr(nvidia, "get_cuda_free_mib", lambda: [cuda_free or cards[0][1]])
    monkeypatch.setattr(nvidia, "lone_cuda_sm_count", lambda: sms)
    args = dict(total_mib = 12227, backend = lambda: "cuda", cache_type_kv = None, extra_args = ())
    return lc._muse_spill_ctx(f"/m/{name}", cards, **{**args, **kw})


def test_only_the_timed_file_and_cards(monkeypatch):
    monkeypatch.delenv(SWITCH, raising = False)
    for free in (10241, 10440, 11182, 12226):
        assert _ctx(monkeypatch, cards = ((0, free),)) == 65536
    assert _ctx(monkeypatch, cards = ((0, 10240),)) == 0
    assert _ctx(monkeypatch, cards = ((0, 10241),), total_mib = 10240) == 0  # an empty 10 GB card
    assert _ctx(monkeypatch, total_mib = 16303) == 0  # a 16 GB card with other programs on it
    assert _ctx(monkeypatch, platform = "linux") == 0
    assert _ctx(monkeypatch, name = "Muse-Glimmer-1.5-30B-UD-Q3_K_XL.gguf") == 0
    assert _ctx(monkeypatch, cards = ((0, 11182), (1, 11182))) == 0
    assert _ctx(monkeypatch, backend = lambda: "rocm") == 0
    assert _ctx(monkeypatch, cache_type_kv = "f16") == 65536
    assert _ctx(monkeypatch, cache_type_kv = "q8_0") == 0
    assert _ctx(monkeypatch, extra_args = ("--fit-target", "2048")) == 0
    assert _ctx(monkeypatch, ram = 32767) == _ctx(monkeypatch, commit = 49151) == 0
    assert _ctx(monkeypatch, commit = None) == 65536  # not read
    assert _ctx(monkeypatch, ram_total = 63487) == 0  # a 48 GB PC could lose the page lock
    # Other programs: up to 512 MiB of them are not in --fit-target. The timed launch had 742.
    for others, want in ((67, 65536), (68, 0), (512, 0), (513, 65536), (742, 65536)):
        assert _ctx(monkeypatch, cards = ((0, 10440),), cuda_free = 10440 + others) == want
    assert (
        _ctx(monkeypatch, cuda_free = 12228) == 0
    )  # not a reading of this card, so not in --fit-target
    monkeypatch.setenv("LLAMA_ARG_DEVICE", "CUDA0")
    assert _ctx(monkeypatch, cards = ((0, 10440),), cuda_free = 11182) == 0
    monkeypatch.delenv("LLAMA_ARG_DEVICE")
    assert _ctx(monkeypatch, sms = 70) == _ctx(monkeypatch, sms = None) == 65536
    assert _ctx(monkeypatch, sms = 80) == 0  # RTX 3080 Ti
    monkeypatch.setenv(SWITCH, "off")
    assert _ctx(monkeypatch) == 0


def test_a_restart_counts_the_launch_without_the_longer_context():
    backend = lc.LlamaCppBackend()
    backend._metal_oom_key = lambda intent: "key"
    argv = ["llama-server", "-m", f"/m/{NAME}", "-c", "65536", "--fit-target", "1294"]
    backend._launched_argv, backend._process_env = argv, ({}, {})
    backend._kv_cache_context_total = 65536
    for before, want in ((32768, ("32768", "1544")), (0, ("65536", "1294"))):
        backend._ctx_before_muse_spill = before
        backend._note_gpu_oom_strike(None)
        crashed = backend._gpu_oom_crashed_launch[0]
        assert (H.flag(crashed, "-c"), H.flag(crashed, "--fit-target")) == want
        assert backend._gpu_oom_crashed_ctx == int(want[0])


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_twice_the_context_gives_up_less_than_a_layer(tmp_path):
    cell = "cuda-{}|muse_glimmer_q4kxl|v{}|g4|r64|auto".format
    win, moved = [cell("win", 12)], ("-c", "--fit-target", "--port")
    still = [cell("linux", 12), cell("win", 8), cell("win", 10), cell("win", 16)]
    on, off = H.plan_variants(tmp_path, [(win + still, {}), (win + still, {SWITCH: "off"})])

    def rest(argv):
        return [a for i, a in enumerate(argv) if a not in moved and argv[i - 1] not in moved]

    for cid in win:
        new, old = on[cid][2], off[cid][2]
        assert (H.flag(old, "-c"), H.flag(old, "--fit-target")) == ("32768", None)
        # 1,024 MiB less the 250 that the longer context may take
        assert (H.flag(new, "-c"), H.flag(new, "--fit-target")) == ("65536", "774")
        assert H.flag(new, "--parallel") == "1"
        assert len(rest(new)) == len(rest(old))
    for cid in still:
        assert on[cid][1] == off[cid][1]
