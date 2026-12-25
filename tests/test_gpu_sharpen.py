"""Tests for GPU In-VRAM Unsharp Mask."""

import math
import warnings
import numpy as np
import pytest

warnings.filterwarnings("ignore", category=UserWarning, module="cupy")

from batchresize.sharpen import SharpenConfig, apply_sharpen

try:
    import cupy as cp
    _GPU_AVAILABLE = cp.cuda.is_available()
except Exception:
    _GPU_AVAILABLE = False


@pytest.mark.skipif(not _GPU_AVAILABLE, reason="CUDA/CuPy not available")
class TestGpuSharpen:
    def test_gpu_returns_cupy_array(self):
        img_np = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        img_gpu = cp.asarray(img_np)
        cfg = SharpenConfig.from_preset("standard")
        out_gpu = apply_sharpen(img_gpu, cfg)
        assert isinstance(out_gpu, cp.ndarray)
        assert out_gpu.shape == (100, 100, 3)
        assert out_gpu.dtype == cp.uint8

    def test_gpu_precision_matches_opencv_reference(self):
        import cv2

        cfg = SharpenConfig(enabled=True, preset="standard", amount=1.2, radius=1.0, threshold=2)
        h, w = 120, 120
        rgb = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)

        # OpenCV reference
        ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
        y = ycrcb[:, :, 0].astype(np.float32)
        ksize = int(math.ceil(cfg.radius * 3.0)) * 2 + 1
        blur = cv2.GaussianBlur(y, (ksize, ksize), cfg.radius, cfg.radius)
        diff = y - blur
        if cfg.threshold > 0:
            diff = np.where(np.abs(diff) >= float(cfg.threshold), diff, 0.0)
        sharp_y = np.clip(y + cfg.amount * diff + 0.5, 0.0, 255.0).astype(np.uint8)
        ycrcb[:, :, 0] = sharp_y
        ref_rgb = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)

        # GPU in-VRAM
        rgb_gpu = cp.asarray(rgb)
        out_gpu = apply_sharpen(rgb_gpu, cfg)
        out_np = out_gpu.get()

        diff_map = np.abs(ref_rgb.astype(int) - out_np.astype(int))
        assert np.max(diff_map) <= 1
        assert np.mean(diff_map <= 1) == 1.0

    def test_gpu_rgba_preserves_alpha(self):
        h, w = 60, 60
        rgba = np.random.randint(0, 256, (h, w, 4), dtype=np.uint8)
        rgba_gpu = cp.asarray(rgba)
        cfg = SharpenConfig.from_preset("weak")
        out_gpu = apply_sharpen(rgba_gpu, cfg)
        out_np = out_gpu.get()

        # Alpha channel must be bit-exact identical
        np.testing.assert_array_equal(out_np[:, :, 3], rgba[:, :, 3])

    def test_gpu_constant_field_preservation(self):
        img_np = np.full((50, 50, 3), 150, dtype=np.uint8)
        img_gpu = cp.asarray(img_np)
        cfg = SharpenConfig(enabled=True, amount=2.0, radius=1.5, threshold=0)
        out = apply_sharpen(img_gpu, cfg).get()
        assert np.max(np.abs(out.astype(int) - 150)) == 0

    def test_gpu_edge_enhancement(self):
        img_np = np.zeros((40, 40, 3), dtype=np.uint8)
        img_np[:, 20:] = 180
        img_gpu = cp.asarray(img_np)
        cfg = SharpenConfig(enabled=True, amount=1.0, radius=1.0, threshold=0)
        out = apply_sharpen(img_gpu, cfg).get()
        assert out[20, 19, 0] <= img_np[20, 19, 0]
        assert out[20, 20, 0] >= img_np[20, 20, 0]

    def test_gpu_threshold_suppresses_low_amplitude_noise(self):
        base_np = np.full((40, 40, 3), 120, dtype=np.uint8)
        base_np[20, 20] = 121
        base_gpu = cp.asarray(base_np)
        cfg = SharpenConfig(enabled=True, amount=2.0, radius=1.0, threshold=3)
        out = apply_sharpen(base_gpu, cfg).get()
        np.testing.assert_array_equal(base_np, out)
