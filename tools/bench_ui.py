"""Measure real Tk render/interaction timings of the desktop UI.

Usage: python tools/bench_ui.py [--profile]
"""
from __future__ import annotations
import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tkinter as tk  # noqa: E402
from batchresize.gui import BatchResizeUI  # noqa: E402
from batchresize import ui_view  # noqa: E402

ui_view._THEME_STATE_FILE = ROOT / ".batchresize-ui-bench.json"


def pump(app, n=1):
    for _ in range(n):
        app.update()


def bench_theme(app, rounds=3):
    v = app.view
    seq = ["dark", "neon", "light"]
    times = []
    for _ in range(rounds):
        for name in seq:
            t0 = time.perf_counter()
            v.apply_theme(name)
            app.update_idletasks()
            app.update()
            times.append((name, (time.perf_counter() - t0) * 1000))
    return times


def bench_resize(app, steps=24, dw=14):
    w0, h0 = app.winfo_width(), app.winfo_height()
    t0 = time.perf_counter()
    for i in range(steps):
        app.geometry(f"{w0 + (dw if i % 2 == 0 else 0)}x{h0}")
        app.update()
    total = (time.perf_counter() - t0) * 1000
    app.geometry(f"{w0}x{h0}")
    app.update()
    return total, total / steps


def bench_sash(app, steps=12):
    v = app.view
    x, y = v.cols_paned.sash_coord(0)
    t0 = time.perf_counter()
    for i in range(steps):
        v.cols_paned.sash_place(0, x - (i % 2) * 20, y)
        app.update()
    total = (time.perf_counter() - t0) * 1000
    v.cols_paned.sash_place(0, x, y)
    app.update()
    return total, total / steps


def bench_pages(app):
    t0 = time.perf_counter()
    for i in (1, 2, 3, 0, 2, 0):
        app.view.nav[i].invoke()
        app.update()
    return (time.perf_counter() - t0) * 1000


def main():
    app = BatchResizeUI()
    app.geometry("1280x860")
    app.update()
    pump(app, 3)

    print("== theme switch (ms per switch) ==")
    for name, ms in bench_theme(app, rounds=2):
        print(f"  -> {name:5s}: {ms:8.1f} ms")

    print("== window resize ==")
    for _ in range(2):
        total, per = bench_resize(app)
        print(f"  total {total:8.1f} ms, per step {per:6.1f} ms")

    print("== cols sash place (12 steps) ==")
    for _ in range(2):
        total, per = bench_sash(app)
        print(f"  total {total:8.1f} ms, per step {per:6.1f} ms")

    print(f"== page switches (6x): {bench_pages(app):8.1f} ms ==")

    if "--profile" in sys.argv:
        pr = cProfile.Profile()
        pr.enable()
        app.view.apply_theme("dark")
        app.update_idletasks()
        app.update()
        app.view.apply_theme("light")
        app.update_idletasks()
        app.update()
        pr.disable()
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(25)
        print("== profile: 2 theme switches ==")
        print(s.getvalue())

        pr = cProfile.Profile()
        pr.enable()
        bench_resize(app, steps=12)
        pr.disable()
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(25)
        print("== profile: 12 resize steps ==")
        print(s.getvalue())

    for timer in app.tk.call("after", "info"):
        app.after_cancel(timer)
    app.destroy()


if __name__ == "__main__":
    main()
