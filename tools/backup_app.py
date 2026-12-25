"""Create a self-contained ZIP backup of the application.

Usage:
    python tools/backup_app.py                # -> backups/imageresizer-backup-<timestamp>.zip
    python tools/backup_app.py --no-models    # skip models/*.onnx (smaller archive)
    python tools/backup_app.py --with-weights # also include models/_src/*.pth
    python tools/backup_app.py --out D:/my.zip

Included: source code, tests, docs, requirements, tools, launchers, ONNX models.
Excluded: virtualenv, .git, caches, working folders (input/output/testdata),
generated outputs, previous backups, raw .pth weights (unless --with-weights).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import zipfile
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]

EXCLUDED_DIRS = {
    ".venv", ".git", "__pycache__", ".pytest_cache", ".mypy_cache",
    "input", "output", "testdata", "backups", "graphify-out", ".workbuddy-ai",
    ".idea", ".vscode", "node_modules",
    "out_gpu", "out_cpu", "bench_out", "bench_thumb_256", "bench_large_1600",
    "tune_out",
}
EXCLUDED_FILES = {".batchresize-ui.json", ".batchresize-ui-bench.json"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".pyd.tmp", ".log", ".tmp", ".part", ".zip"}


def _skip(path: Path, include_models: bool, include_weights: bool) -> bool:
    rel = path.relative_to(PROJECT_DIR)
    parts = rel.parts
    if any(part in EXCLUDED_DIRS for part in parts[:-1]):
        return True
    name = path.name
    if name in EXCLUDED_FILES or path.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    if parts and parts[0] == "models":
        if not include_models:
            return True
        if not include_weights and "_src" in parts[1:2]:
            return True
    return False


def build_backup(out_path: Path | None = None, include_models: bool = True,
                 include_weights: bool = False, quiet: bool = False) -> Path:
    if out_path is None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out_path = PROJECT_DIR / "backups" / f"imageresizer-backup-{stamp}.zip"
    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    for root, dirs, names in os.walk(PROJECT_DIR):
        root_path = Path(root)
        dirs[:] = sorted(d for d in dirs if not _skip(root_path / d, include_models, include_weights)
                         and d not in EXCLUDED_DIRS)
        for name in sorted(names):
            path = root_path / name
            if _skip(path, include_models, include_weights):
                continue
            if path.resolve() == out_path:
                continue
            files.append(path)
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    count = 0
    total = 0
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in files:
            arc = path.relative_to(PROJECT_DIR).as_posix()
            try:
                zf.write(path, arc)
                count += 1
                total += path.stat().st_size
            except OSError as exc:
                if not quiet:
                    print(f"skip {arc}: {exc}")
    tmp.replace(out_path)
    if not quiet:
        print(f"backup: {out_path}")
        print(f"files : {count}, source size {total / 1048576:.1f} MiB, archive {out_path.stat().st_size / 1048576:.1f} MiB")
    return out_path


def verify_backup(path: Path) -> tuple[int, int]:
    """Return (file count, archive MiB) and raise on a corrupt archive."""
    path = Path(path)
    with zipfile.ZipFile(path) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"corrupt member in backup: {bad}")
        return len(zf.infolist()), path.stat().st_size / 1048576


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ZIP backup of the imageresizer app")
    parser.add_argument("--out", default=None, help="output .zip path (default: backups/imageresizer-backup-<timestamp>.zip)")
    parser.add_argument("--no-models", action="store_true", help="do not include models/*.onnx")
    parser.add_argument("--with-weights", action="store_true", help="also include raw models/_src/*.pth weights")
    parser.add_argument("--verify", action="store_true", help="verify archive integrity after writing")
    args = parser.parse_args(argv)
    path = build_backup(Path(args.out) if args.out else None,
                        include_models=not args.no_models,
                        include_weights=args.with_weights)
    if args.verify:
        count, size = verify_backup(path)
        print(f"verify: OK, {count} entries, {size:.1f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
