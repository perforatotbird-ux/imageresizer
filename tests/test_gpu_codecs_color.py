"""Tests for GPU batch decoding of non-JPEG formats (PNG, WebP, TIFF, BMP) and GPU P3/sRGB color handling."""

import io
import warnings
import numpy as np
import pytest
from PIL import Image, ImageCms

warnings.filterwarnings("ignore", category=UserWarning, module="cupy")

from batchresize.color_management import SRGB_ICC_BYTES, get_icc_profile_kind
from batchresize.pipeline import Pipeline, RunOptions

try:
    from batchresize.gpu_backend import GpuEngine
    _engine = GpuEngine()
    _GPU_AVAILABLE, _ = _engine.self_test()
except Exception:
    _GPU_AVAILABLE = False


@pytest.mark.skipif(not _GPU_AVAILABLE, reason="CUDA GPU not available")
class TestGpuCodecsAndColor:
    @pytest.mark.parametrize("fmt", ["PNG", "WEBP", "TIFF", "BMP"])
    def test_gpu_decode_non_jpeg_formats(self, tmp_path, fmt):
        src_dir = tmp_path / "src"
        src_dir.mkdir()
        out_dir = tmp_path / "out"

        im = Image.new("RGB", (120, 90), color=(80, 160, 240))
        ext = "tif" if fmt == "TIFF" else fmt.lower()
        im.save(src_dir / f"test.{ext}", format=fmt)

        engine = GpuEngine()
        opts = RunOptions(
            input_dir=src_dir,
            output_dir=out_dir,
            max_w=60,
            max_h=45,
            workers=1,
            batch_size=1,
        )
        report = Pipeline(opts, engine, "gpu", progress=False).run()

        assert report["processed"] == 1
        assert report["failed"] == 0
        assert report["fallback_files"] == 0
        out_file = out_dir / src_dir.name / "test.jpg"
        assert out_file.exists()
        with Image.open(out_file) as out_im:
            assert out_im.size == (60, 45)

    def test_gpu_srgb_icc_not_falling_back(self, tmp_path):
        src_dir = tmp_path / "src"
        src_dir.mkdir()
        out_dir = tmp_path / "out"

        im = Image.new("RGB", (100, 100), color=(200, 100, 50))
        im.save(src_dir / "photo_srgb.jpg", "JPEG", icc_profile=SRGB_ICC_BYTES)

        engine = GpuEngine()
        opts = RunOptions(
            input_dir=src_dir,
            output_dir=out_dir,
            max_w=50,
            max_h=50,
            workers=1,
            batch_size=1,
        )
        report = Pipeline(opts, engine, "gpu", progress=False).run()

        assert report["processed"] == 1
        assert report["fallback_files"] == 0
        assert out_dir.joinpath(src_dir.name, "photo_srgb.jpg").exists()

    def test_gpu_grayscale_decode(self, tmp_path):
        src_dir = tmp_path / "src"
        src_dir.mkdir()
        out_dir = tmp_path / "out"

        im = Image.new("L", (80, 80), color=128)
        im.save(src_dir / "gray.png", "PNG")

        engine = GpuEngine()
        opts = RunOptions(
            input_dir=src_dir,
            output_dir=out_dir,
            max_w=40,
            max_h=40,
            workers=1,
            batch_size=1,
        )
        report = Pipeline(opts, engine, "gpu", progress=False).run()

        assert report["processed"] == 1
        assert report["fallback_files"] == 0
        assert out_dir.joinpath(src_dir.name, "gray.jpg").exists()

    def test_gpu_p3_conversion_precision(self):
        engine = GpuEngine()
        import cupy as cp

        # Generate sample P3 pixels
        np_p3 = np.array([
            [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            [[128, 128, 128], [200, 100, 50], [30, 200, 120]],
        ], dtype=np.uint8)

        p3_gpu = cp.asarray(np_p3)
        srgb_gpu = engine.convert_display_p3_to_srgb(p3_gpu)
        srgb_np = srgb_gpu.get()

        assert srgb_np.shape == np_p3.shape
        assert srgb_np.dtype == np.uint8
        # Red in P3 expands in sRGB to max clamp:
        assert srgb_np[0, 0, 0] == 255
        # Neutral gray stays neutral:
        assert abs(int(srgb_np[1, 0, 0]) - int(srgb_np[1, 0, 1])) <= 1
        assert abs(int(srgb_np[1, 0, 1]) - int(srgb_np[1, 0, 2])) <= 1

    def test_gpu_encode_webp_and_png(self):
        engine = GpuEngine()
        import cupy as cp

        arr = cp.zeros((80, 80, 3), dtype=cp.uint8)
        arr[20:60, 20:60] = 180

        webp_bytes = engine.encode(arr, quality=85, subsampling=0, format="webp")
        assert len(webp_bytes) > 0
        assert webp_bytes.startswith(b"RIFF") and b"WEBP" in webp_bytes[:16]

        png_bytes = engine.encode(arr, quality=85, subsampling=0, format="png")
        assert len(png_bytes) > 0
        assert png_bytes.startswith(b"\x89PNG")
