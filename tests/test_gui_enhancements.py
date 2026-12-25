"""Tests for JPEG enhancement filter activation in the modern UI."""
from pathlib import Path
import pytest

tk = pytest.importorskip("tkinter", reason="Tkinter not installed in this interpreter")
from batchresize.gui import BatchResizeUI
from batchresize.enhancements import ENHANCE_PRESETS, parse_enhancements
from batchresize.profiles import build_profile


@pytest.fixture
def app():
    try:
        instance = BatchResizeUI()
        instance.update()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    errors = []
    instance.report_callback_exception = lambda *e: errors.append(e)
    yield instance
    if instance._is_running():
        instance._cancel()
    for timer in instance.tk.call("after", "info"):
        instance.after_cancel(timer)
    instance.destroy()
    assert not errors, errors


def test_enhancement_variables_defaults(app):
    assert app.enhance_preset_var.get() == "off"
    assert app.chroma_denoise_var.get() == "off"
    assert app.clarity_var.get() == "off"
    assert app.vibrance_var.get() == "0"
    assert app.auto_levels_var.get() is False
    assert app.dither_var.get() is True


def test_enhancement_ui_widgets_present(app):
    assert hasattr(app, "enhance_preset_combo")
    assert hasattr(app, "chroma_denoise_combo")
    assert hasattr(app, "clarity_combo")
    assert hasattr(app, "vibrance_scale")
    assert hasattr(app.view, "auto_levels_check")
    assert hasattr(app.view, "dither_check")
    assert hasattr(app.view, "enhance_preset_hint")
    assert "off" in app.enhance_preset_combo["values"]
    assert "portrait" in app.enhance_preset_combo["values"]
    assert "landscape" in app.enhance_preset_combo["values"]


def test_select_portrait_preset(app):
    app.enhance_preset_combo.set("portrait")
    app._on_enhance_preset_change()
    app.update()

    assert app.enhance_preset_var.get() == "portrait"
    assert app.chroma_denoise_var.get() == "weak"
    assert app.clarity_var.get() == "weak"
    assert app.vibrance_var.get() == "12"
    assert app.auto_levels_var.get() is False
    assert app.sharpen_preset_var.get() == "weak"
    assert "Портрет" in app.view.enhance_preset_hint.cget("text")
    assert "фильтры: portrait" in app.view.summary_quality.get()


def test_select_landscape_preset(app):
    app.enhance_preset_combo.set("landscape")
    app._on_enhance_preset_change()
    app.update()

    assert app.enhance_preset_var.get() == "landscape"
    assert app.chroma_denoise_var.get() == "off"
    assert app.clarity_var.get() == "strong"
    assert app.vibrance_var.get() == "25"
    assert app.auto_levels_var.get() is True
    assert app.sharpen_preset_var.get() == "standard"
    assert "Пейзаж" in app.view.enhance_preset_hint.cget("text")
    assert "фильтры: landscape" in app.view.summary_quality.get()


def test_detail_change_marks_custom(app):
    app.enhance_preset_combo.set("portrait")
    app._on_enhance_preset_change()
    app.update()

    # User manually overrides clarity to strong
    app.clarity_combo.set("strong")
    app._on_enhance_detail_change()
    app.update()

    assert app.enhance_preset_var.get() == "custom"
    assert "Пользовательская" in app.view.enhance_preset_hint.cget("text")


def test_vibrance_scale_slider(app):
    app._on_vibrance_scale(35.2)
    app.update()

    assert app.vibrance_var.get() == "35"
    assert app.view.vibrance_metric_label.cget("text") == "+35%"
    assert app.enhance_preset_var.get() == "custom"


def test_collect_options_includes_enhancements(app):
    app.enhance_preset_combo.set("web_punchy")
    app._on_enhance_preset_change()
    app.update()

    opts = app._preview_params()
    assert "enhancements" in opts
    enh = opts["enhancements"]
    assert enh["preset"] == "web_punchy"
    assert enh["dither"] is True
    assert enh["clarity_preset"] == "standard"
    assert round(enh["vibrance_amount"], 2) == 0.18

    cfg = parse_enhancements(**enh)
    assert cfg.preset == "web_punchy"
    assert cfg.has_any_active is True


def test_build_args_cli_flags(app, tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    dst = tmp_path / "dst"
    dst.mkdir()
    app.input_var.set(str(src))
    app.output_var.set(str(dst))

    # Landscape preset flags
    app.enhance_preset_combo.set("landscape")
    app._on_enhance_preset_change()
    app.update()

    args = app._build_arguments()
    assert "--enhance-preset" in args
    idx = args.index("--enhance-preset")
    assert args[idx + 1] == "landscape"
    assert "--auto-levels" in args
    assert "--clarity" in args
    assert args[args.index("--clarity") + 1] == "strong"
    assert "--vibrance" in args
    assert args[args.index("--vibrance") + 1] == "0.25"


def test_build_args_custom_and_no_dither(app, tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    dst = tmp_path / "dst"
    dst.mkdir()
    app.input_var.set(str(src))
    app.output_var.set(str(dst))

    app.enhance_preset_var.set("custom")
    app.chroma_denoise_var.set("standard")
    app.clarity_var.set("weak")
    app.vibrance_var.set("-15")
    app.auto_levels_var.set(True)
    app.dither_var.set(False)
    app.update()

    args = app._build_arguments()
    assert "--chroma-denoise" in args
    assert args[args.index("--chroma-denoise") + 1] == "standard"
    assert "--clarity" in args
    assert args[args.index("--clarity") + 1] == "weak"
    assert "--vibrance" in args
    assert args[args.index("--vibrance") + 1] == "-0.15"
    assert "--auto-levels" in args
    assert "--no-dither" in args


def test_profile_roundtrip_with_enhancements(app):
    app.enhance_preset_combo.set("portrait")
    app._on_enhance_preset_change()
    app.update()

    profile = app._profile_from_ui("Test Enhance Profile")
    assert "enhancements" in profile.to_dict()

    # Reset UI to off
    app.enhance_preset_combo.set("off")
    app._on_enhance_preset_change()
    assert app.enhance_preset_var.get() == "off"

    # Apply saved profile
    app._apply_profile(profile)
    assert app.enhance_preset_var.get() == "portrait"
    assert app.chroma_denoise_var.get() == "weak"
    assert app.clarity_var.get() == "weak"
    assert app.vibrance_var.get() == "12"


def test_controls_disable_when_running(app):
    app.view.set_running(True)
    assert app.enhance_preset_combo.instate(["disabled"])
    assert app.chroma_denoise_combo.instate(["disabled"])
    assert app.clarity_combo.instate(["disabled"])
    assert app.vibrance_scale.instate(["disabled"])
    assert app.view.auto_levels_check.instate(["disabled"])
    assert app.view.dither_check.instate(["disabled"])

    app.view.set_running(False)
    assert app.enhance_preset_combo.instate(["!disabled"])
    assert app.chroma_denoise_combo.instate(["!disabled"])
    assert app.clarity_combo.instate(["!disabled"])
    assert app.vibrance_scale.instate(["!disabled"])
    assert app.view.auto_levels_check.instate(["!disabled"])
    assert app.view.dither_check.instate(["!disabled"])
