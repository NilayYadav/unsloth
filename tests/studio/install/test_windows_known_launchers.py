# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Smart App Control refuses the launchers uv makes (pip.exe, hf.exe), so an install swaps them."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from importlib.metadata import distributions
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


_spec = importlib.util.spec_from_file_location(
    "launchers_install_python_stack", REPO_ROOT / "studio" / "install_python_stack.py"
)
stack = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = stack
_spec.loader.exec_module(stack)

LAUNCHER = b"MZ known"
UV = b"MZ made by uv for this environment only"


def _package(site: Path, name: str, scripts: dict, files: dict) -> Path:
    info = site / f"{name}-1.0.dist-info"
    info.mkdir(parents = True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text(
        "".join(f"[{group}]\n{lines}\n" for group, lines in scripts.items())
    )
    for leaf, data in files.items():
        (site.parent.parent / "Scripts" / leaf).write_bytes(data)
    rows = [f"../../Scripts/{leaf},sha256=x,{len(data)}\n" for leaf, data in files.items()]
    (info / "RECORD").write_text("".join(rows) + f"{info.name}/METADATA,,\n{info.name}/RECORD,,\n")
    return info / "RECORD"


@pytest.fixture
def venv(tmp_path):
    (tmp_path / "Scripts").mkdir()
    site = tmp_path / "Lib" / "site-packages"
    site.mkdir(parents = True)
    return tmp_path, site, tmp_path / "Scripts"


def test_swap_keeps_names_and_record(venv):
    _, site, scripts = venv
    record = _package(
        site,
        "pip",
        {
            "console_scripts": "pip = pip._internal.cli.main:main\npip3 = pip._internal.cli.main:main"
        },
        {"pip.exe": UV, "pip3.exe": UV, "pip3.13.exe": UV},
    )
    assert stack._use_known_launchers(site, scripts, LAUNCHER) == 3
    for name in ("pip", "pip3", "pip3.13"):
        assert (scripts / f"{name}.exe").read_bytes() == LAUNCHER
        script = (scripts / f"{name}-script.py").read_text()
        assert script.startswith(f"#!{stack._launcher_python(scripts)}\n")
        assert "from pip._internal.cli.main import main" in script
        compile(script, name, "exec")
        # Python gets the long form of the path from the launcher.
        assert repr("\\\\?\\")[1:-1] in script
        assert f"../../Scripts/{name}-script.py,sha256=" in record.read_text()
    before = record.read_bytes()
    assert stack._use_known_launchers(site, scripts, LAUNCHER) == 0
    assert record.read_bytes() == before
    # `unsloth studio update` ends with a check of every size in RECORD.
    (dist,) = distributions(path = [str(site)])
    for file in dist.files:
        if file.size is not None:
            assert Path(dist.locate_file(file)).stat().st_size == file.size


def test_updated_package_is_swapped_again(venv):
    _, site, scripts = venv
    entry = {"console_scripts": "hf = hub.cli:app.run"}
    record = _package(site, "hub", entry, {"hf.exe": UV})
    assert stack._use_known_launchers(site, scripts, LAUNCHER) == 1
    assert "from hub.cli import app\n" in (scripts / "hf-script.py").read_text()
    assert "sys.exit(app.run())" in (scripts / "hf-script.py").read_text()
    (scripts / "hf.exe").write_bytes(UV)
    assert stack._use_known_launchers(site, scripts, LAUNCHER) == 1
    assert record.read_text().count("hf-script.py") == 1


def test_other_programs_stay(venv):
    _, site, scripts = venv
    # Only NAME = module:function runs through a script; unsloth.exe has its own backups.
    _package(site, "unsloth", {"console_scripts": "unsloth = unsloth_cli:app"}, {"unsloth.exe": UV})
    _package(site, "gui", {"gui_scripts": "win = gui:main"}, {"win.exe": UV})
    _package(site, "ninja", {"console_scripts": "other = ninja:main"}, {"ninja.exe": UV})
    assert stack._use_known_launchers(site, scripts, LAUNCHER) == 0
    assert sorted(p.name for p in scripts.iterdir()) == ["ninja.exe", "unsloth.exe", "win.exe"]
    assert {p.read_bytes() for p in scripts.iterdir()} == {UV}


def test_a_running_launcher_is_left_for_the_next_update(venv, monkeypatch):
    _, site, scripts = venv
    entry = {"console_scripts": "one = m:f\ntwo = m:f"}
    _package(site, "m", entry, {"one.exe": UV, "two.exe": UV})
    real = os.replace

    def refuse(source, target):
        if Path(target).name == "one.exe":
            raise PermissionError(13, "in use")
        real(source, target)

    monkeypatch.setattr(stack.os, "replace", refuse)
    assert stack._use_known_launchers(site, scripts, LAUNCHER) == 1
    assert (scripts / "one.exe").read_bytes() == UV
    assert not list(scripts.glob("*.part"))


def test_the_script_names_python_in_ascii(tmp_path):
    # The launcher reads that line in the ANSI code page and Python in UTF-8.
    assert (
        stack._launcher_python(Path("C:/a b/Scripts")) == f'"{Path("C:/a b/Scripts/python.exe")}"'
    )
    assert stack._launcher_python(Path("C:/J\u00fcrgen/Scripts")) == "Scripts\\python.exe"


@pytest.mark.parametrize("folder", ["with a space", "J\u00fcrgen"])
@pytest.mark.skipif(sys.platform != "win32", reason = "starts Windows programs")
def test_real_launcher_starts_the_entry_point(tmp_path, folder):
    pytest.importorskip("setuptools")
    prefix = tmp_path / folder
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(prefix)], check = True)
    site, scripts = prefix / "Lib" / "site-packages", prefix / "Scripts"
    launcher = stack._known_launcher(prefix)
    assert launcher and launcher.startswith(b"MZ")
    (site / "demo.py").write_text(
        "import sys\ndef main():\n    print(sys.argv[0], sys.argv[1:])\n    return 3\n"
    )
    _package(site, "demo", {"console_scripts": "demo = demo:main"}, {"demo.exe": UV * 1000})
    assert stack._use_known_launchers(site, scripts, launcher) == 1
    ran = subprocess.run([str(scripts / "demo.exe"), "a b", 'c"d'], capture_output = True, text = True)
    assert (ran.returncode, ran.stdout.strip()) == (
        3,
        f"{scripts / 'demo'} ['a b', 'c\"d']",
    ), ran.stderr
    assert not list(prefix.glob("launcher-*"))
