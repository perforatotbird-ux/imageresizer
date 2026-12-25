"""Themes: light, dark and neon green palettes apply cleanly and round-trip."""
import json
from pathlib import Path
import pytest

tk = pytest.importorskip("tkinter", reason="Tkinter not installed in this interpreter")
from batchresize.gui import BatchResizeUI
from batchresize import ui_view


@pytest.fixture
def app(tmp_path, monkeypatch):
    # Isolate persisted theme preference per test.
    state = tmp_path / "ui-theme.json"
    monkeypatch.setattr(ui_view, "_THEME_STATE_FILE", state)
    instance = BatchResizeUI()
    instance.geometry("1360x880")
    instance.update()
    yield instance, state
    for timer in instance.tk.call("after", "info"):
        instance.after_cancel(timer)
    instance.destroy()


def _norm(w, color):
    r, g, b = w.winfo_rgb(color)
    return f"#{r >> 8:02x}{g >> 8:02x}{b >> 8:02x}"


def test_dark_and_neon_themes_apply_and_round_trip(app):
    inst, state = app
    v = inst.view
    assert v.theme_name == "light"
    light_settings = _norm(v.settings, v.settings.cget("bg"))
    light_accent = style_bg(v, "Primary.TButton")
    assert light_settings == "#ffffff"

    # Switch via the actual header button widgets.
    v._theme_buttons["dark"].invoke()
    inst.update()
    assert v.theme_name == "dark"
    assert state.read_text(encoding="utf-8") == json.dumps({"theme": "dark"})
    dark_p = ui_view.PALETTES["dark"]
    assert _norm(v.settings, v.settings.cget("bg")) == dark_p["card_bg"].lower()
    assert _norm(inst.log, inst.log.cget("bg")) == dark_p["log_bg"].lower()
    assert _norm(inst.log, inst.log.cget("fg")) == dark_p["log_fg"].lower()
    assert _norm(v.preview_canvas, v.preview_canvas.cget("background")) == dark_p["preview_bg"].lower()
    assert style_bg(v, "Primary.TButton") == dark_p["accent"].lower()
    assert style_bg(v, v.nav[0].cget("style")) == dark_p["side_active_bg"].lower()
    brand = [w for w in v.nav[0].master.winfo_children() if w.__class__.__name__ == "DesignerBrand"][0]
    assert str(brand.canvas.itemcget(1, "fill")).lower() == dark_p["accent"].lower()
    # Input entries are dark too
    assert style_bg(v, "TEntry", "fieldbackground") == dark_p["entry_bg"].lower()

    # Switch to neon green.
    v._theme_buttons["neon"].invoke()
    inst.update()
    neon_p = ui_view.PALETTES["neon"]
    assert v.theme_name == "neon"
    assert _norm(v.settings, v.settings.cget("bg")) == neon_p["card_bg"].lower()
    assert style_bg(v, "Primary.TButton") == "#00ff66"
    assert style_bg(v, "Primary.TButton", "foreground") == neon_p["accent_text"].lower()
    assert style_bg(v, "TEntry", "fieldbackground") == neon_p["entry_bg"].lower()

    # Full round-trip back to light restores original colors.
    v._theme_buttons["light"].invoke()
    inst.update()
    assert v.theme_name == "light"
    assert _norm(v.settings, v.settings.cget("bg")) == light_settings
    assert style_bg(v, "Primary.TButton") == light_accent
    assert _norm(inst.log, inst.log.cget("bg")) == "#17243b"
    assert str(brand.canvas.itemcget(1, "fill")).lower() == ui_view.PALETTES["light"]["accent"].lower()


def style_bg(v, style_name, option="background"):
    return _norm(v.app, ui_view.ttk.Style(v.app).lookup(style_name, option))


def test_saved_theme_loaded_on_startup(app):
    inst, state = app
    inst.view.apply_theme("neon")
    inst.update()
    state_file = Path(ui_view._THEME_STATE_FILE)
    assert json.loads(state_file.read_text(encoding="utf-8")) == {"theme": "neon"}
    assert ui_view._load_theme_name() == "neon"
