"""Output layout: results live under <output>/<input folder name>/ preserving hierarchy."""

import json
from pathlib import Path

from PIL import Image

from batchresize.cli import main as cli_main


def _save(path: Path, size=(80, 60), color=(120, 50, 200)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def _make_test_tree(base: Path) -> Path:
    src = base / "Test"
    _save(src / "top.png")
    _save(src / "sub" / "deep" / "nested.jpg", color=(10, 200, 30))
    (src / "sub" / "empty_leaf").mkdir(parents=True)
    (src / "completely_empty").mkdir(parents=True)
    _save(src / "clash" / "same.png", color=(255, 0, 0))
    _save(src / "clash" / "same.jpg", color=(0, 255, 0))
    return src


def test_input_folder_name_wraps_full_hierarchy(tmp_path):
    src = _make_test_tree(tmp_path)
    out = tmp_path / "output"

    code = cli_main(["-i", str(src), "-o", str(out), "--backend", "cpu", "--quiet"])
    assert code == 0

    root_out = out / "Test"
    assert (root_out / "top.jpg").is_file()
    assert (root_out / "sub" / "deep" / "nested.jpg").is_file()
    assert (root_out / "sub" / "empty_leaf").is_dir()
    assert (root_out / "completely_empty").is_dir()
    assert not (root_out / "top.png").exists()

    # Old flat paths must not be created alongside the wrapped tree.
    assert not (out / "top.jpg").exists()
    assert not (out / "sub").exists()

    # Same-stem collisions are still disambiguated inside their mirrored subfolder.
    assert (root_out / "clash" / "same.jpg").is_file()
    assert (root_out / "clash" / "same__2.jpg").is_file()

    # Resume manifest records paths relative to the chosen output root.
    state = json.loads((out / ".batchresize-state.json").read_text(encoding="utf-8"))
    outputs = {entry["output"] for entry in state["entries"].values()}
    assert "Test/top.jpg" in outputs
    assert "Test/sub/deep/nested.jpg" in outputs


def test_wrapped_layout_verified_resume_skips(tmp_path):
    src = _make_test_tree(tmp_path)
    out = tmp_path / "out"

    argv = ["-i", str(src), "-o", str(out), "--backend", "cpu", "--quiet"]
    assert cli_main(argv) == 0
    target = out / "Test" / "top.jpg"
    mtime = target.stat().st_mtime_ns

    assert cli_main([*argv, "--skip-existing"]) == 0
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["skipped"] == rep["discovered"]
    assert rep["processed"] == 0
    assert target.stat().st_mtime_ns == mtime


def test_flat_output_flag_restores_flat_layout(tmp_path):
    src = _make_test_tree(tmp_path)
    out = tmp_path / "flat"

    code = cli_main([
        "-i", str(src), "-o", str(out),
        "--backend", "cpu", "--quiet", "--flat-output",
    ])
    assert code == 0
    assert (out / "top.jpg").is_file()
    assert (out / "sub" / "deep" / "nested.jpg").is_file()
    assert not (out / "Test").exists()
