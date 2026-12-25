"""Unit and integration tests for enhancement filters:
Dithering, Chroma Denoise, Vibrance, Clarity, and Auto-Levels.
"""

from __future__ import annotations

import numpy as np
import pytest
from pathlib import Path

from batchresize.enhancements import (
    AutoLevelsConfig,
    ChromaDenoiseConfig,
    ClarityConfig,
    EnhanceConfig,
    EnhancementError,
    ENHANCE_PRESETS,
    VibranceConfig,
    apply_auto_levels,
    apply_chroma_denoise,
    apply_clarity,
    apply_vibrance,
    parse_enhancements,
)
from batchresize.color_management import linear_to_srgb, srgb_to_linear
from batchresize.pipeline import Pipeline, RunOptions

try:
    from batchresize.gpu_backend import GpuEngine
    _gpu = GpuEngine()
    _GPU_AVAILABLE, _ = _gpu.self_test()
except Exception:
    _GPU_AVAILABLE = False


class TestEnhancementConfigs:
    def test_presets(self):
        for name in ("off", "portrait", "landscape", "product", "web_punchy"):
            cfg = EnhanceConfig.from_preset(name)
            assert cfg.preset == name
            assert cfg.dither is True

        assert not EnhanceConfig.from_preset("off").has_any_active
        assert EnhanceConfig.from_preset("portrait").has_any_active
        assert EnhanceConfig.from_preset("portrait").chroma_denoise.enabled
        assert EnhanceConfig.from_preset("portrait").clarity.enabled
        assert EnhanceConfig.from_preset("portrait").vibrance.enabled
        assert not EnhanceConfig.from_preset("portrait").auto_levels.enabled

        assert EnhanceConfig.from_preset("landscape").auto_levels.enabled
        assert EnhanceConfig.from_preset("landscape").clarity.amount == 0.35

    def test_parse_enhancements_overrides(self):
        # Override preset values
        cfg = parse_enhancements(
            preset="portrait",
            chroma_denoise_radius=2.5,
            clarity_amount=0.5,
            vibrance_amount=0.3,
            auto_levels=True,
            auto_levels_clip=0.002,
            dither=False,
        )
        assert cfg.dither is False
        assert cfg.chroma_denoise.enabled is True
        assert cfg.chroma_denoise.radius == 2.5
        assert cfg.clarity.amount == 0.5
        assert cfg.vibrance.amount == 0.3
        assert cfg.auto_levels.enabled is True
        assert cfg.auto_levels.clip_percent == 0.002

    def test_validation_errors(self):
        with pytest.raises(EnhancementError):
            ChromaDenoiseConfig(radius=-1.0)
        with pytest.raises(EnhancementError):
            ChromaDenoiseConfig(radius=25.0)
        with pytest.raises(EnhancementError):
            ClarityConfig(amount=5.0)
        with pytest.raises(EnhancementError):
            VibranceConfig(amount=2.0)
        with pytest.raises(EnhancementError):
            AutoLevelsConfig(clip_percent=0.1)
        with pytest.raises(EnhancementError):
            EnhanceConfig.from_preset("invalid_preset")


class TestDithering:
    def test_cpu_dither_mean_zero(self):
        # Linear light gradient [0.0..1.0]
        lin = np.linspace(0.1, 0.9, 100000, dtype=np.float32)
        non_dithered = linear_to_srgb(lin, dither=False)
        dithered = linear_to_srgb(lin, dither=True)

        # Max noise is at most +/- 1 LSB
        assert np.max(np.abs(dithered.astype(int) - non_dithered.astype(int))) <= 1
        # Mean expected noise E[d] must be zero (statistically within 0.02 LSB)
        mean_err = abs(float(np.mean(dithered.astype(float) - non_dithered.astype(float))))
        assert mean_err < 0.02

    @pytest.mark.skipif(not _GPU_AVAILABLE, reason="CUDA GPU not available")
    def test_gpu_dither(self):
        engine = GpuEngine()
        arr_h = np.linspace(0.0, 1.0, 512 * 512 * 3, dtype=np.float32).reshape(512, 512, 3)
        arr_d = engine.cp.asarray(arr_h, dtype=engine.cp.float32)
        out_d = engine.apply_dither(arr_d, dither=True)
        out_h = out_d.get()

        assert out_h.dtype == np.uint8
        assert out_h.shape == (512, 512, 3)
        # Ensure values span full range
        assert np.min(out_h) == 0
        assert np.max(out_h) == 255


class TestChromaDenoise:
    def test_grayscale_monochrome_bit_exact(self):
        # Monochromatic grayscale image where R == G == B
        rng = np.random.default_rng(42)
        gray = rng.integers(0, 256, (64, 64), dtype=np.uint8)
        img = np.repeat(gray[:, :, None], 3, axis=2)

        out = apply_chroma_denoise(img, radius=2.0, is_bgr=True)
        # In a neutral image, Cb=0, Cr=0, so denoising must not change any pixel
        assert np.array_equal(img, out)

    def test_luma_preservation(self):
        # Random colorful image
        rng = np.random.default_rng(123)
        img = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
        b, g, r = img[:, :, 0].astype(float), img[:, :, 1].astype(float), img[:, :, 2].astype(float)
        y_in = 0.299 * r + 0.587 * g + 0.114 * b

        out = apply_chroma_denoise(img, radius=1.8, is_bgr=True)
        bo, go, ro = out[:, :, 0].astype(float), out[:, :, 1].astype(float), out[:, :, 2].astype(float)
        y_out = 0.299 * ro + 0.587 * go + 0.114 * bo

        mae_luma = np.mean(np.abs(y_out - y_in))
        # Due to 8-bit integer quantization rounding, MAE must be < 0.5
        assert mae_luma < 0.5

    def test_rgba_preserves_alpha(self):
        img = np.full((32, 32, 4), 128, dtype=np.uint8)
        img[:, :, 3] = 77  # distinctive alpha
        out = apply_chroma_denoise(img, radius=1.5, is_bgr=True)
        assert out.shape == (32, 32, 4)
        assert np.all(out[:, :, 3] == 77)

    @pytest.mark.skipif(not _GPU_AVAILABLE, reason="CUDA GPU not available")
    def test_gpu_parity(self):
        engine = GpuEngine()
        rng = np.random.default_rng(999)
        # Create image in RGB for GPU
        img_rgb = rng.integers(0, 256, (120, 120, 3), dtype=np.uint8)
        cpu_out = apply_chroma_denoise(img_rgb, radius=1.8, is_bgr=False)

        gpu_arr = engine.to_device(img_rgb)
        gpu_out = engine.apply_chroma_denoise(gpu_arr, radius=1.8).get()

        diff = np.abs(cpu_out.astype(int) - gpu_out.astype(int))
        assert np.max(diff) <= 2  # integer rounding differences
        assert np.mean(diff) < 0.5


class TestVibrance:
    def test_skin_tone_protection(self):
        # Synthetic patch: Skin tone (R=210, G=160, B=130) vs Sky blue (R=100, G=160, B=220)
        skin = np.array([[[130, 160, 210]]], dtype=np.uint8)  # BGR
        sky  = np.array([[[220, 160, 100]]], dtype=np.uint8)  # BGR

        out_skin = apply_vibrance(skin, amount=0.5, is_bgr=True)
        out_sky  = apply_vibrance(sky, amount=0.5, is_bgr=True)

        diff_skin = np.sum(np.abs(out_skin.astype(int) - skin.astype(int)))
        diff_sky  = np.sum(np.abs(out_sky.astype(int) - sky.astype(int)))

        # Sky saturation boost must be significantly larger than skin boost (>3x)
        assert diff_sky >= 3 * diff_skin

    def test_neutral_gray_untouched(self):
        gray = np.array([[[100, 100, 100]]], dtype=np.uint8)
        out = apply_vibrance(gray, amount=0.8, is_bgr=True)
        assert np.array_equal(gray, out)

    def test_negative_vibrance(self):
        # Desaturate
        colored = np.array([[[50, 100, 200]]], dtype=np.uint8)  # BGR
        out = apply_vibrance(colored, amount=-0.5, is_bgr=True)
        # Difference from mean luminance must decrease
        y = 0.299 * 200 + 0.587 * 100 + 0.114 * 50
        in_spread = abs(200 - y)
        out_spread = abs(int(out[0, 0, 2]) - y)
        assert out_spread < in_spread

    @pytest.mark.skipif(not _GPU_AVAILABLE, reason="CUDA GPU not available")
    def test_gpu_parity(self):
        engine = GpuEngine()
        rng = np.random.default_rng(555)
        img_rgb = rng.integers(0, 256, (100, 100, 3), dtype=np.uint8)

        cpu_out = apply_vibrance(img_rgb, amount=0.35, is_bgr=False)
        gpu_arr = engine.to_device(img_rgb)
        gpu_out = engine.apply_vibrance(gpu_arr, amount=0.35).get()

        diff = np.abs(cpu_out.astype(int) - gpu_out.astype(int))
        assert np.max(diff) <= 2
        assert np.mean(diff) < 0.3


class TestClarity:
    def test_flat_region_untouched(self):
        flat = np.full((80, 80, 3), 128, dtype=np.uint8)
        out = apply_clarity(flat, amount=0.5, is_bgr=True)
        assert np.array_equal(flat, out)

    def test_edge_microcontrast(self):
        img = np.full((64, 64, 3), 100, dtype=np.uint8)
        img[20:44, 20:44] = 160  # center bright block
        out = apply_clarity(img, amount=0.5, is_bgr=True)

        # Microcontrast should enhance the contrast boundary without overflowing
        assert np.max(out) >= 160
        assert np.min(out) <= 100

    def test_highlight_shadow_protection(self):
        # Pure black (0) and pure white (255) must not blow out
        extreme = np.zeros((32, 32, 3), dtype=np.uint8)
        extreme[:16] = 0
        extreme[16:] = 255
        out = apply_clarity(extreme, amount=0.8, is_bgr=True)
        assert np.all(out[:16] == 0)
        assert np.all(out[16:] == 255)

    @pytest.mark.skipif(not _GPU_AVAILABLE, reason="CUDA GPU not available")
    def test_gpu_parity(self):
        engine = GpuEngine()
        rng = np.random.default_rng(777)
        img_rgb = rng.integers(20, 235, (128, 128, 3), dtype=np.uint8)

        cpu_out = apply_clarity(img_rgb, amount=0.4, radius=3.0, is_bgr=False)
        gpu_arr = engine.to_device(img_rgb)
        gpu_out = engine.apply_clarity(gpu_arr, amount=0.4, radius=3.0).get()

        diff = np.abs(cpu_out.astype(int) - gpu_out.astype(int))
        assert np.max(diff) <= 8
        assert np.mean(diff) < 2.0


class TestAutoLevels:
    def test_dynamic_range_stretch(self):
        # Compressed dynamic range [60, 180]
        rng = np.random.default_rng(888)
        compressed = rng.integers(60, 181, (100, 100, 3), dtype=np.uint8)
        out = apply_auto_levels(compressed, clip_percent=0.001, is_bgr=True)

        assert np.min(out) < np.min(compressed)
        assert np.max(out) > np.max(compressed)

    def test_full_range_untouched(self):
        # Full range image spanning uniform [0, 255]
        row = np.linspace(0, 255, 256, dtype=np.uint8)
        full = np.tile(row, (100, 1))[:, :, None].repeat(3, axis=2)
        out = apply_auto_levels(full, clip_percent=0.001, is_bgr=True)
        # Should remain unchanged since range (255 - 0) >= 235
        assert np.array_equal(full, out)

    @pytest.mark.skipif(not _GPU_AVAILABLE, reason="CUDA GPU not available")
    def test_gpu_parity(self):
        engine = GpuEngine()
        rng = np.random.default_rng(333)
        compressed = rng.integers(60, 181, (128, 128, 3), dtype=np.uint8)

        cpu_out = apply_auto_levels(compressed, clip_percent=0.001, is_bgr=False)
        gpu_arr = engine.to_device(compressed)
        gpu_out = engine.apply_auto_levels(gpu_arr, clip_percent=0.001).get()

        diff = np.abs(cpu_out.astype(int) - gpu_out.astype(int))
        assert np.max(diff) <= 4
        assert np.mean(diff) < 1.0


class TestPipelineIntegration:
    def test_pipeline_e2e_cpu(self, tmp_path: Path):
        from PIL import Image
        from batchresize.cpu_backend import CpuEngine

        in_dir = tmp_path / "in"
        out_dir = tmp_path / "out"
        in_dir.mkdir()

        # Create test JPEG
        img = Image.new("RGB", (300, 300), (200, 150, 100))
        img.save(in_dir / "test.jpg", quality=90)

        opts = RunOptions(
            input_dir=in_dir,
            output_dir=out_dir,
            max_w=150,
            max_h=150,
            enhancements=EnhanceConfig.from_preset("portrait"),
        )
        engine = CpuEngine()
        pipe = Pipeline(opts, engine, backend="cpu")
        rep = pipe.run()

        out_file = out_dir / in_dir.name / "test.jpg"
        assert out_file.is_file()
        assert out_file.stat().st_size > 0

        # Check report data
        assert rep["enhancements"]["preset"] == "portrait"
        assert rep["enhancements"]["chroma_denoise"]["enabled"] is True

    @pytest.mark.skipif(not _GPU_AVAILABLE, reason="CUDA GPU not available")
    def test_pipeline_e2e_gpu(self, tmp_path: Path):
        from PIL import Image

        in_dir = tmp_path / "in"
        out_dir = tmp_path / "out"
        in_dir.mkdir()

        # Create test JPEG
        img = Image.new("RGB", (400, 400), (180, 120, 90))
        img.save(in_dir / "test_gpu.jpg", quality=90)

        opts = RunOptions(
            input_dir=in_dir,
            output_dir=out_dir,
            max_w=200,
            max_h=200,
            enhancements=EnhanceConfig.from_preset("landscape"),
        )
        engine = GpuEngine()
        pipe = Pipeline(opts, engine, backend="gpu")
        rep = pipe.run()

        out_file = out_dir / in_dir.name / "test_gpu.jpg"
        assert out_file.is_file()
        assert out_file.stat().st_size > 0

        assert rep["enhancements"]["preset"] == "landscape"
        assert rep["enhancements"]["auto_levels"]["enabled"] is True
