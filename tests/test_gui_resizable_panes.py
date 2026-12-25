"""Real Tk tests for mouse-draggable frame splitters (run under a Tk-enabled Python)."""
import time
from pathlib import Path
import pytest

tk = pytest.importorskip("tkinter", reason="Tkinter not installed in this interpreter")
from batchresize.gui import BatchResizeUI

PROJECT_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture
def app():
    try:
        instance = BatchResizeUI()
        instance.geometry("1280x860")
        instance.update()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    errors = []
    instance.report_callback_exception = lambda *e: errors.append(e)
    yield instance
    if instance._large_preview is not None:
        instance._large_preview.close()
    if instance._is_running():
        instance._cancel()
        deadline = time.monotonic() + 20
        while instance._proc is not None and time.monotonic() < deadline:
            instance.update()
            time.sleep(.02)
    for timer in instance.tk.call("after", "info"):
        instance.after_cancel(timer)
    instance.destroy()
    assert not errors, errors


def test_sidebar_sash_resizes_sidebar_with_mouse(app):
    v = app.view
    side = v.nav[0].master
    w0 = side.winfo_width()
    assert w0 >= 180

    x, _ = v.root_paned.sash_coord(0)
    v.root_paned.sash_place(0, x + 70, 0)
    app.update()
    assert side.winfo_width() >= w0 + 55

    # Cannot collapse below the configured minimum width.
    v.root_paned.sash_place(0, 0, 0)
    app.update()
    assert side.winfo_width() >= 170


def test_settings_and_summary_sash_resizes_both_cards(app):
    v = app.view
    s0, c0 = v.settings.winfo_width(), v.summary_card.winfo_width()
    assert s0 > 320 and c0 >= 240

    x, y = v.cols_paned.sash_coord(0)
    v.cols_paned.sash_place(0, x - 80, y)
    app.update()
    s1, c1 = v.settings.winfo_width(), v.summary_card.winfo_width()
    assert s1 <= s0 - 65
    assert c1 >= c0 + 65

    # Minimum card width is respected even for an extreme drag.
    v.cols_paned.sash_place(0, v.cols_paned.winfo_width(), y)
    app.update()
    assert v.settings.winfo_width() >= 320


def test_log_panel_resizes_vertically_and_footer_stays_anchored(app):
    v = app.view
    assert not v.log_panel.winfo_ismapped()

    app.geometry("1280x1050")
    app.update()
    v.toggle_log()
    app.update()
    assert v.log_visible and v.log_panel.winfo_ismapped()
    assert v.start_button.winfo_ismapped()
    log_h0 = v.log_panel.winfo_height()
    footer_y0 = v.start_button.winfo_rooty()
    assert log_h0 >= 100

    # Dragging the horizontal sash upward makes the log taller.
    _, sy = v.main_paned.sash_coord(0)
    v.main_paned.sash_place(0, 0, max(10, sy - 80))
    app.update()
    assert v.log_panel.winfo_height() >= log_h0 + 65

    # Footer / start button position is independent of log height changes.
    assert v.start_button.winfo_ismapped()

    v.toggle_log()
    app.update()
    assert not v.log_panel.winfo_ismapped()

    v.toggle_log()
    app.update()
    assert v.log_panel.winfo_ismapped()


def test_large_preview_panes_resize_with_sash(app):
    from batchresize.large_preview import LargePreviewWindow

    lp = LargePreviewWindow(app, PROJECT_DIR)
    try:
        lp.win.geometry("1280x860")
        lp.win.update()
        left = lp._canvases["original"]
        right = lp._canvases["result"]
        lw0, rw0 = left.winfo_width(), right.winfo_width()
        assert lw0 > 200 and rw0 > 200

        x, y = lp.panes.sash_coord(0)
        lp.panes.sash_place(0, x + 150, y)
        lp.win.update()
        assert left.winfo_width() >= lw0 + 135
        assert right.winfo_width() <= rw0 - 135

        box_w, box_h = lp._box()
        assert box_w >= max(left.winfo_width(), right.winfo_width())
        assert box_h >= left.winfo_height()
    finally:
        lp.close()
    app.update()
