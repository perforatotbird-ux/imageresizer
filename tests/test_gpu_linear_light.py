import numpy as np
import pytest
from PIL import Image

from batchresize.color_management import (
    SRGB_TO_LINEAR_LUT,
    composite_linear_bg,
    linear_to_srgb,
    srgb_to_linear,
)
from batchresize.geometry import Plan
from batchresize.pipeline import Pipeline, RunOptions
from batchresize.resampling import separable_resample_float

try:
    from batchresize.gpu_backend import GpuEngine, GpuUnavailable
    _engine = GpuEngine()
    _GPU_AVAILABLE, _ = _engine.self_test()
except Exception:
    _GPU_AVAILABLE = False


@pytest.mark.skipif(not _GPU_AVAILABLE, reason="CUDA GPU not available")
def test_gpu_linear_light_resample_precision():
    engine = GpuEngine()
    rng = np.random.default_rng(123)
    img_np = (rng.random((600, 800, 3)) * 255).astype(np.uint8)

    plan = Plan(800, 600, 400, 300, 0.0, 0.0, 800.0, 600.0)

    # 1. GPU linear-light resample
    gpu_arr = engine.to_device(img_np)
    gpu_out = engine.resize(gpu_arr, plan, linear_light=True)
    gpu_res = gpu_out.get()

    # 2. CPU reference linear-light resample
    cpu_lin = srgb_to_linear(img_np)
    cpu_resized_lin = separable_resample_float(cpu_lin, plan, "lanczos3")
    cpu_res = linear_to_srgb(cpu_resized_lin)

    # Check precision
    diff = np.abs(gpu_res.astype(int) - cpu_res.astype(int))
    max_diff = np.max(diff)
    match_pct = np.mean(diff == 0) * 100.0

    assert max_diff <= 1, f"Max difference was {max_diff}, expected <= 1 LSB"
    assert match_pct > 99.0, f"Match percentage was {match_pct}%, expected > 99%"


@pytest.mark.skipif(not _GPU_AVAILABLE, reason="CUDA GPU not available")
def test_gpu_linear_light_alpha_composite():
    engine = GpuEngine()

    # Create semi-transparent RGBA image: half red with 50% alpha
    img_rgba = np.full((100, 100, 4), [255, 0, 0, 128], dtype=np.uint8)
    bg = (255, 255, 255)

    gpu_rgba = engine.to_device(img_rgba)
    gpu_rgb = engine.alpha_to_rgb(gpu_rgba, bg, linear_light=True)
    res = gpu_rgb.get()

    # In linear light:
    # Red lin = 1.0, White lin = 1.0
    # Blended = (1.0, 0.0, 0.0) * 0.50196 + (1.0, 1.0, 1.0) * 0.49804
    # Blended = (1.0, 0.49804, 0.49804)
    # linear_to_srgb(0.49804) ~= 188-189 (bright pink)
    # If blended in gamma: 0 * 0.5 + 255 * 0.5 = 127 (dark muddy pink)
    assert res[50, 50, 0] >= 250
    assert res[50, 50, 1] > 180  # Linear light produces brighter, cleaner blend
    assert res[50, 50, 2] > 180


@pytest.mark.skipif(not _GPU_AVAILABLE, reason="CUDA GPU not available")
def test_gpu_pipeline_linear_light_end_to_end(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    dst = tmp_path / "dst"

    # Create test JPEG
    rng = np.random.default_rng(99)
    arr = (rng.random((300, 400, 3)) * 255).astype(np.uint8)
    img_path = src / "test.jpg"
    Image.fromarray(arr).save(img_path, "JPEG", quality=95)

    opts = RunOptions(
        input_dir=src,
        output_dir=dst,
        max_w=200,
        max_h=150,
        mode="contain",
        linear_light=True,
        quality=80,
        subsampling=0,
        fallback=True,
    )
    engine = GpuEngine(filter_name=opts.filter_name)
    pipe = Pipeline(opts, engine, "gpu", progress=False, files=[img_path])
    report = pipe.run()

    assert report["processed"] == 1
    assert report["failed"] == 0
    assert report["fallback_files"] == 0, f"Expected 0 fallbacks, got {report['fallback_files']}"
    assert (dst / src.name / "test.jpg").is_file()

    # Verify actual route used GPU
    assert report["backend_counts"].get("nvimgcodec-auto", 0) == 1
