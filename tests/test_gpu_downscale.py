"""Tests for GPU In-VRAM Downscaling on size limit."""

import warnings
import numpy as np
import pytest
from PIL import Image

warnings.filterwarnings("ignore", category=UserWarning, module="cupy")

from batchresize.pipeline import Pipeline, RunOptions

try:
    from batchresize.gpu_backend import GpuEngine
    _engine = GpuEngine()
    _GPU_AVAILABLE, _ = _engine.self_test()
except Exception:
    _GPU_AVAILABLE = False


@pytest.mark.skipif(not _GPU_AVAILABLE, reason="CUDA/GPU engine not available")
class TestGpuDownscale:
    def test_gpu_allow_downscale_on_size_limit(self, tmp_path):
        src_dir = tmp_path / "src"
        src_dir.mkdir()
        out_dir = tmp_path / "out"

        # Create high-entropy noise image
        np.random.seed(42)
        noise = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
        img_path = src_dir / "noise.jpg"
        Image.fromarray(noise).save(img_path, quality=95)

        engine = GpuEngine()
        opts = RunOptions(
            input_dir=src_dir,
            output_dir=out_dir,
            max_w=300,
            max_h=300,
            quality=80,
            min_quality=40,
            max_file_size=3000,
            allow_downscale_on_size_limit=True,
            workers=1,
            batch_size=1,
        )
        report = Pipeline(opts, engine, "gpu", progress=False).run()

        assert report["target_size_achieved"] is True
        out_file = out_dir / src_dir.name / "noise.jpg"
        assert out_file.exists()
        assert out_file.stat().st_size <= 3000
        with Image.open(out_file) as im:
            # Verified downscaled resolution achieved on GPU
            assert im.size[0] < 300 or im.size[1] < 300
