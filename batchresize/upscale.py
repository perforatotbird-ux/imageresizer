"""Neural image upscaling (Real-ESRGAN family) for the desktop app.

Engine
------
Inference runs on ONNX Runtime: the DirectML execution provider uses the GPU
through DirectX 12 (works on the GTX 1060 / Pascal without cuDNN) and falls
back to the CPU provider when DirectML is unavailable.  Model weights are
downloaded from the official Real-ESRGAN GitHub releases and converted to
ONNX (``models/<id>.onnx``); the conversion needs PyTorch and is only required
once per model (``python -m batchresize --upscale-download-model <id>``).

The module stays import-light: NumPy/Pillow/ONNX Runtime/PyTorch are imported
lazily so the GUI can read the catalogue without loading the runtime.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import urllib.request
from dataclasses import dataclass, field, asdict
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_DIR / "models"
WEIGHTS_DIR = MODELS_DIR / "_src"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class UpscaleModel:
    id: str
    title: str
    arch: str            # 'rrdb' (RRDBNet) or 'srvgg' (SRVGGNetCompact)
    scale: int
    weight_name: str
    weight_url: str
    size_mb: float
    tags: tuple[str, ...]
    description: str
    default_tile: int
    num_block: int = 23
    num_conv: int = 32
    num_feat: int = 64
    num_grow_ch: int = 32

    @property
    def onnx_name(self) -> str:
        return f"{self.id}.onnx"


_GH = "https://github.com/xinntao/Real-ESRGAN/releases/download"

MODEL_CATALOG: tuple[UpscaleModel, ...] = (
    UpscaleModel(
        id="realesrgan_x4plus",
        title="Real-ESRGAN x4plus",
        arch="rrdb",
        scale=4,
        weight_name="RealESRGAN_x4plus.pth",
        weight_url=f"{_GH}/v0.1.0/RealESRGAN_x4plus.pth",
        size_mb=64.0,
        tags=("фото", "качество"),
        description=(
            "Основная модель Real-ESRGAN: максимальная детализация фото, 4×. "
            "23 RRDB-блока, тяжелее остальных — на GTX 1060 6GB запускайте с "
            "плиткой 256 и перекрытием 16 (на 6 ГБ VRAM)."
        ),
        default_tile=256,
    ),
    UpscaleModel(
        id="realesrgan_x2plus",
        title="Real-ESRGAN x2plus",
        arch="rrdb",
        scale=2,
        weight_name="RealESRGAN_x2plus.pth",
        weight_url=f"{_GH}/v0.2.1/RealESRGAN_x2plus.pth",
        size_mb=64.0,
        tags=("фото", "качество", "2x"),
        description=(
            "Та же архитектура RRDB, но увеличение 2× (pixel-unshuffle на входе). "
            "Меньше нагрузка на память и вдвое меньший результат."
        ),
        default_tile=512,
    ),
    UpscaleModel(
        id="realesr_general_x4v3",
        title="RealESRGAN general x4v3",
        arch="srvgg",
        scale=4,
        weight_name="realesr-general-x4v3.pth",
        weight_url=f"{_GH}/v0.2.5.0/realesr-general-x4v3.pth",
        size_mb=4.7,
        tags=("фото", "быстро", "универсальная"),
        description=(
            "Компактная универсальная модель (SRVGG, 32 слоя): в разы быстрее "
            "x4plus при близком качестве, отлично подходит для пакетной обработки."
        ),
        default_tile=512,
        num_conv=32,
    ),
    UpscaleModel(
        id="realesrgan_x4plus_anime_6b",
        title="Real-ESRGAN x4plus anime 6B",
        arch="rrdb",
        scale=4,
        weight_name="RealESRGAN_x4plus_anime_6B.pth",
        weight_url=f"{_GH}/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        size_mb=17.9,
        tags=("аниме", "иллюстрации", "качество"),
        description=(
            "Версия x4plus для аниме и иллюстраций (6 RRDB-блоков): чистые "
            "контуры, быстрее полной x4plus, хорошо работает с плиткой 256."
        ),
        default_tile=256,
        num_block=6,
    ),
    UpscaleModel(
        id="realesr_animevideov3",
        title="RealESRGAN animevideo v3",
        arch="srvgg",
        scale=4,
        weight_name="realesr-animevideov3.pth",
        weight_url=f"{_GH}/v0.2.5.0/realesr-animevideov3.pth",
        size_mb=2.5,
        tags=("аниме", "быстро"),
        description=(
            "Самая лёгкая модель (SRVGG, 16 слоёв): мгновенный 4× для аниме, "
            "рисунков и скриншотов, минимальная нагрузка на GPU."
        ),
        default_tile=512,
        num_conv=16,
    ),
)

MODELS_BY_ID: dict[str, UpscaleModel] = {m.id: m for m in MODEL_CATALOG}
DEFAULT_MODEL_ID = "realesr_general_x4v3"

DEVICE_LABELS = {
    "auto": "Авто (DirectML → CPU)",
    "gpu": "GPU (DirectML / DirectX 12)",
    "cpu": "CPU (ONNX Runtime)",
}
FORMAT_LABELS = {"png": "PNG (без потерь)", "jpeg": "JPEG", "same": "Как у исходника"}
ALPHA_LABELS = {"lanczos": "Lanczos (плавно)", "nearest": "Nearest (быстро)"}
SHARPEN_LABELS = {"off": "Выкл", "weak": "Слабая", "standard": "Стандартная"}

# name -> settings; the GUI fills its fields from these, the CLI accepts --upscale-preset
PRESETS: dict[str, dict] = {
    "photo_x4_fast": {
        "title": "Фото 4× — быстро (general x4v3)",
        "model": "realesr_general_x4v3", "device": "auto", "tile": 512, "overlap": 16,
        "format": "png", "jpeg_quality": 92, "alpha": "lanczos", "sharpen": "off", "threads": 0,
    },
    "photo_x4_quality": {
        "title": "Фото 4× — максимум качества (x4plus)",
        "model": "realesrgan_x4plus", "device": "auto", "tile": 256, "overlap": 16,
        "format": "png", "jpeg_quality": 95, "alpha": "lanczos", "sharpen": "off",
    },
    "photo_x2_quality": {
        "title": "Фото 2× — качество (x2plus)",
        "model": "realesrgan_x2plus", "device": "auto", "tile": 512, "overlap": 16,
        "format": "png", "jpeg_quality": 95, "alpha": "lanczos", "sharpen": "off",
    },
    "anime_x4_quality": {
        "title": "Аниме 4× — качество (anime 6B)",
        "model": "realesrgan_x4plus_anime_6b", "device": "auto", "tile": 256, "overlap": 16,
        "format": "png", "jpeg_quality": 95, "alpha": "lanczos", "sharpen": "off",
    },
    "anime_x4_fast": {
        "title": "Аниме 4× — быстро (animevideo v3)",
        "model": "realesr_animevideov3", "device": "auto", "tile": 512, "overlap": 16,
        "format": "png", "jpeg_quality": 92, "alpha": "lanczos", "sharpen": "off", "threads": 0,
    },
    "cpu_universal": {
        "title": "CPU — универсальный 4× (без GPU)",
        "model": "realesr_general_x4v3", "device": "cpu", "tile": 128, "overlap": 16,
        "format": "png", "jpeg_quality": 92, "alpha": "lanczos", "sharpen": "off", "threads": 8,
    },
}


def model_path(model: UpscaleModel | str) -> Path:
    spec = MODELS_BY_ID[model] if isinstance(model, str) else model
    return MODELS_DIR / spec.onnx_name


def weight_path(model: UpscaleModel | str) -> Path:
    spec = MODELS_BY_ID[model] if isinstance(model, str) else model
    return WEIGHTS_DIR / spec.weight_name


def is_installed(model: UpscaleModel | str) -> bool:
    try:
        return model_path(model).is_file() and model_path(model).stat().st_size > 1024
    except OSError:
        return False


def model_labels() -> list[str]:
    """Human-readable combo entries (catalog order)."""
    out = []
    for m in MODEL_CATALOG:
        status = "установлена" if is_installed(m) else "не скачана"
        out.append(f"{m.title} · {m.scale}× · {'/'.join(m.tags)} · [{status}]")
    return out


def model_by_label(label: str) -> UpscaleModel:
    for m, text in zip(MODEL_CATALOG, model_labels()):
        if text == label:
            return m
    title = label.split(" · ")[0].strip()
    for m in MODEL_CATALOG:
        if m.title == title:
            return m
    return MODELS_BY_ID[DEFAULT_MODEL_ID]


# ---------------------------------------------------------------------------
# Torch architectures (only needed to convert official .pth weights to ONNX)
# Adapted from Real-ESRGAN / BasicSR (BSD-3-Clause, (c) Xintao Wang).
# ---------------------------------------------------------------------------
def _build_torch_model(spec: UpscaleModel, weights_file: Path):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ResidualDenseBlock(nn.Module):
        def __init__(self, num_feat=64, num_grow_ch=32):
            super().__init__()
            self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
            self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
            self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
            self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
            self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        def forward(self, x):
            x1 = self.lrelu(self.conv1(x))
            x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
            x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
            x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
            x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
            return x5 * 0.2 + x

    class RRDB(nn.Module):
        def __init__(self, num_feat, num_grow_ch=32):
            super().__init__()
            self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
            self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
            self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

        def forward(self, x):
            out = self.rdb3(self.rdb2(self.rdb1(x)))
            return out * 0.2 + x

    class RRDBNet(nn.Module):
        def __init__(self, num_in_ch=3, num_out_ch=3, scale=4, num_feat=64,
                     num_block=23, num_grow_ch=32):
            super().__init__()
            self.scale = scale
            in_ch = num_in_ch * 4 if scale == 2 else num_in_ch * 16 if scale == 1 else num_in_ch
            self.conv_first = nn.Conv2d(in_ch, num_feat, 3, 1, 1)
            self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
            self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        def forward(self, x):
            feat = F.pixel_unshuffle(x, 2) if self.scale == 2 else x
            feat = self.conv_first(feat)
            feat = feat + self.conv_body(self.body(feat))
            feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode='nearest')))
            feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode='nearest')))
            return self.conv_last(self.lrelu(self.conv_hr(feat)))

    class SRVGGNetCompact(nn.Module):
        def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4):
            super().__init__()
            self.upscale = upscale
            body = [nn.Conv2d(num_in_ch, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
            for _ in range(num_conv):
                body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
                body.append(nn.PReLU(num_parameters=num_feat))
            body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
            self.body = nn.ModuleList(body)
            self.upsampler = nn.PixelShuffle(upscale)

        def forward(self, x):
            out = x
            for layer in self.body:
                out = layer(out)
            out = self.upsampler(out)
            return out + F.interpolate(x, scale_factor=self.upscale, mode='nearest')

    checkpoint = torch.load(weights_file, map_location="cpu", weights_only=True)
    state = checkpoint.get("params_ema", checkpoint.get("params", checkpoint))
    if spec.arch == "rrdb":
        model = RRDBNet(num_in_ch=3, num_out_ch=3, scale=spec.scale,
                        num_feat=spec.num_feat, num_block=spec.num_block,
                        num_grow_ch=spec.num_grow_ch)
    else:
        model = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=spec.num_feat,
                                num_conv=spec.num_conv, upscale=spec.scale)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def convert_to_onnx(model: UpscaleModel | str, weights_file: Path | None = None,
                    onnx_file: Path | None = None, log=print) -> Path:
    """Convert official .pth weights to ``models/<id>.onnx`` (dynamic H/W)."""
    import torch

    spec = MODELS_BY_ID[model] if isinstance(model, str) else model
    weights_file = Path(weights_file) if weights_file else weight_path(spec)
    onnx_file = Path(onnx_file) if onnx_file else model_path(spec)
    if not weights_file.is_file():
        raise FileNotFoundError(f"weights not found: {weights_file}")
    net = _build_torch_model(spec, weights_file)
    dummy = torch.rand(1, 3, 64, 64)
    onnx_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = onnx_file.with_suffix(".onnx.tmp")
    log(f"convert       : {spec.id} -> {onnx_file.name}")
    torch.onnx.export(
        net, dummy, str(tmp),
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "oh", 3: "ow"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    tmp.replace(onnx_file)
    # quick numerical sanity check on CPU
    try:
        import numpy as np
        import onnxruntime as ort
        sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
        test = np.random.rand(1, 3, 32, 32).astype("float32")
        with torch.no_grad():
            ref = net(torch.from_numpy(test)).numpy()
        got = sess.run(None, {"input": test})[0]
        err = float(np.max(np.abs(ref - got)))
        log(f"verify        : max abs diff vs torch = {err:.5f}")
        if not np.isfinite(err) or err > 0.05:
            raise RuntimeError(f"ONNX export mismatch for {spec.id}: max abs diff {err}")
    except ImportError:
        pass
    return onnx_file


def download_model(model: UpscaleModel | str, log=print, force: bool = False) -> Path:
    """Download the official weights (if needed) and ensure the ONNX model exists."""
    spec = MODELS_BY_ID[model] if isinstance(model, str) else model
    target = model_path(spec)
    if target.is_file() and not force:
        log(f"model         : {spec.id} already installed ({target})")
        return target
    src = weight_path(spec)
    if not src.is_file() or force:
        src.parent.mkdir(parents=True, exist_ok=True)
        tmp = src.with_suffix(".part")
        log(f"download      : {spec.weight_url}")
        with urllib.request.urlopen(spec.weight_url, timeout=60) as resp, open(tmp, "wb") as fh:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            last = time.perf_counter()
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if time.perf_counter() - last > 1.0:
                    last = time.perf_counter()
                    pct = f" ({done * 100 // total}%)" if total else ""
                    log(f"download      : {done / 1048576:.1f} MiB{pct}")
        tmp.replace(src)
    try:
        convert_to_onnx(spec, src, target, log=log)
    except ImportError as exc:
        raise RuntimeError(
            "Для конвертации модели в ONNX нужен PyTorch (pip install torch --index-url "
            "https://download.pytorch.org/whl/cpu). " + str(exc)
        ) from exc
    return target


# ---------------------------------------------------------------------------
# Runtime: ONNX Runtime (DirectML -> CPU) with tiled inference
# ---------------------------------------------------------------------------
class Upscaler:
    """Tiled Real-ESRGAN inference session."""

    def __init__(self, model: UpscaleModel | str, *, device: str = "auto", tile: int = 0,
                 overlap: int = 16, threads: int = 0, log=None):
        import numpy as np
        import onnxruntime as ort

        self.np = np
        self.spec = MODELS_BY_ID[model] if isinstance(model, str) else model
        path = model_path(self.spec)
        if not path.is_file():
            raise FileNotFoundError(
                f"Модель {self.spec.id} не установлена. Скачайте её: "
                f"python -m batchresize --upscale-download-model {self.spec.id}"
            )
        available = ort.get_available_providers()
        providers: list = []
        want_gpu = device in ("auto", "gpu")
        if want_gpu and "DmlExecutionProvider" in available:
            providers.append(("DmlExecutionProvider", {"device_id": 0}))
        if not providers or device == "cpu":
            providers = ["CPUExecutionProvider"]
        if device == "gpu" and "DmlExecutionProvider" not in available:
            raise RuntimeError("DirectML недоступен: установите onnxruntime-directml")
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = 0
        # CPU inference: "threads" sets the ONNX Runtime intra-op pool
        # (measured best around the physical core count).  For DirectML the GPU
        # executes the graph and this setting is irrelevant.
        cpu_only = providers == ["CPUExecutionProvider"]
        if cpu_only and threads and int(threads) > 0:
            options.intra_op_num_threads = int(threads)
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        active = self.session.get_providers()
        self.provider = "DirectML" if "DmlExecutionProvider" in active else "CPU"
        self.input_name = self.session.get_inputs()[0].name
        self.scale = self.spec.scale
        self.tile = int(tile) if tile and int(tile) > 0 else self.spec.default_tile
        self.overlap = max(0, int(overlap))
        self.unit = 2 if self.scale == 2 else 1
        if log is not None:
            log(f"engine        : ONNX Runtime {ort.__version__}, provider={self.provider}, "
                f"model={self.spec.id} ({self.scale}×), tile={self.tile}, overlap={self.overlap}")

    def _run_tile(self, crop):
        np = self.np
        h, w = crop.shape[:2]
        unit = self.unit
        ph = (-h) % unit
        pw = (-w) % unit
        if ph or pw:
            crop = np.pad(crop, ((0, ph), (0, pw), (0, 0)), mode="edge")
        inp = np.ascontiguousarray(crop.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        out = self.session.run(None, {self.input_name: inp})[0]
        out = np.clip(out[0].transpose(1, 2, 0), 0.0, 1.0)
        out = (out * 255.0 + 0.5).astype(np.uint8)
        s = self.scale
        return out[: h * s, : w * s]

    def upscale_rgb(self, rgb, progress=None):
        """Upscale an HxWx3 uint8 RGB array with overlapped tiles."""
        np = self.np
        h, w = rgb.shape[:2]
        s = self.scale
        tile = self.tile
        pad = self.overlap
        out = np.empty((h * s, w * s, 3), dtype=np.uint8)
        ys = list(range(0, h, tile))
        xs = list(range(0, w, tile))
        total = len(ys) * len(xs)
        done = 0
        for y0 in ys:
            y1 = min(y0 + tile, h)
            for x0 in xs:
                x1 = min(x0 + tile, w)
                ry0 = max(0, y0 - pad)
                rx0 = max(0, x0 - pad)
                ry1 = min(h, y1 + pad)
                rx1 = min(w, x1 + pad)
                res = self._run_tile(np.ascontiguousarray(rgb[ry0:ry1, rx0:rx1]))
                oy = (y0 - ry0) * s
                ox = (x0 - rx0) * s
                out[y0 * s:y1 * s, x0 * s:x1 * s] = res[oy:oy + (y1 - y0) * s, ox:ox + (x1 - x0) * s]
                done += 1
                if progress is not None:
                    progress(done, total)
        return out

    def upscale_image(self, image, alpha_mode: str = "lanczos"):
        """Upscale a PIL image (RGB/RGBA/L/P) and return a PIL image."""
        from PIL import Image
        import cv2

        np = self.np
        mode = image.mode
        alpha = None
        if mode in ("RGBA", "LA", "PA"):
            rgba = image.convert("RGBA")
            alpha = np.asarray(rgba.getchannel("A"))
            rgb = np.asarray(rgba.convert("RGB"))
        elif mode in ("L", "1", "I;16", "I", "F"):
            rgb = np.asarray(image.convert("RGB"))
        else:
            rgb = np.asarray(image.convert("RGB"))
        result = self.upscale_rgb(rgb)
        out = Image.fromarray(result, "RGB")
        if alpha is not None:
            h, w = result.shape[:2]
            interp = cv2.INTER_LANCZOS4 if alpha_mode == "lanczos" else cv2.INTER_NEAREST
            alpha_up = cv2.resize(alpha, (w, h), interpolation=interp)
            out = out.convert("RGBA")
            out.putalpha(Image.fromarray(alpha_up, "L"))
        if mode in ("L", "1", "I;16", "I", "F"):
            out = out.convert("L")
        return out


# ---------------------------------------------------------------------------
# Post-processing + batch runner
# ---------------------------------------------------------------------------
def _post_sharpen(image, preset: str):
    """Optional Unsharp Mask after upscaling (reuses the pipeline sharpener)."""
    if preset in (None, "", "off"):
        return image
    try:
        import cv2
        import numpy as np
        from PIL import Image
        from .sharpen import SharpenConfig, apply_sharpen
    except Exception:
        return image
    config = SharpenConfig.from_preset(preset)
    if not config.enabled:
        return image
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    sharp = apply_sharpen(bgr, config)
    rgb = cv2.cvtColor(sharp, cv2.COLOR_BGR2RGB)
    res = Image.fromarray(rgb, "RGB")
    if image.mode == "RGBA":
        res = res.convert("RGBA")
        res.putalpha(image.getchannel("A"))
    elif image.mode in ("L", "1", "I;16", "I", "F"):
        res = res.convert("L")
    return res


def _downscale_max_side(image, max_side: int):
    if not max_side or max_side <= 0:
        return image
    w, h = image.size
    longest = max(w, h)
    if longest <= max_side:
        return image
    k = max_side / float(longest)
    size = (max(1, int(round(w * k))), max(1, int(round(h * k))))
    return image.resize(size, resample=3)  # BICUBIC


@dataclass
class UpscaleOptions:
    input_dir: Path
    output_dir: Path
    model: str = DEFAULT_MODEL_ID
    device: str = "auto"
    tile: int = 0
    overlap: int = 16
    fmt: str = "png"
    jpeg_quality: int = 92
    suffix: str = "_upscaled"
    alpha: str = "lanczos"
    sharpen: str = "off"
    max_side: int = 0
    limit: int = 0
    overwrite: bool = False
    skip_existing: bool = True
    threads: int = 0            # 0 = auto: GPU -> 2 writer threads, CPU -> ORT default
    log: object = None
    cancel_file: Path | None = None


def _cancelled(opts: UpscaleOptions) -> bool:
    path = opts.cancel_file
    if path is None:
        raw = os.environ.get("BATCHRESIZE_CANCEL_FILE")
        path = Path(raw) if raw else None
    return bool(path and path.exists())


def _output_extension(src: Path, fmt: str) -> str:
    if fmt == "png":
        return ".png"
    if fmt == "jpeg":
        return ".jpg"
    ext = src.suffix.lower()
    return ".jpg" if ext in (".jpg", ".jpeg") else ".png"


def run_batch(opts: UpscaleOptions) -> dict:
    """Upscale every image from ``opts.input_dir`` mirroring its folder tree.

    The GPU (DirectML) runs one inference at a time, so the speedup comes from
    overlapping CPU work with it: the next image is decoded in a reader thread
    while the GPU works, and finished results are encoded/written by background
    writer threads.  ``opts.threads`` sets the number of writer threads for GPU
    mode (0 = auto: 2) and the ONNX Runtime intra-op thread count for CPU mode.
    """
    import queue
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image, ImageOps
    from .pipeline import discover, mirror_directory_tree

    log = opts.log or (lambda *_a, **_k: None)
    src_root = Path(opts.input_dir)
    dst_base = Path(opts.output_dir)
    if not src_root.is_dir():
        raise ValueError(f"input folder not found: {src_root}")
    if src_root.resolve() == dst_base.resolve():
        raise ValueError("output folder must differ from the input folder")
    out_root = dst_base / src_root.name
    out_root.mkdir(parents=True, exist_ok=True)
    try:
        mirror_directory_tree(src_root, out_root, dst_base)
    except Exception:
        pass
    files = discover(src_root, exclude=dst_base, limit=opts.limit or None,
                     on_error=lambda p, e: log(f"warn          : {p}: {e}"))
    files = [f for f in files if f.suffix.lower() in IMAGE_EXTENSIONS]
    total = len(files)
    log(f"input         : {src_root}")
    log(f"output dir    : {out_root}")
    log(f"model         : {opts.model} · {MODELS_BY_ID[opts.model].scale}× · device={opts.device} "
        f"tile={opts.tile or 'auto'} overlap={opts.overlap} format={opts.fmt}")
    log(f"files         : {total}")
    if not total:
        return {"total": 0, "done": 0, "failed": 0, "interrupted": False, "elapsed": 0.0}
    upscaler = Upscaler(opts.model, device=opts.device, tile=opts.tile,
                        overlap=opts.overlap, threads=opts.threads, log=log)
    requested = int(opts.threads or 0)
    if upscaler.provider == "CPU":
        n_writers = 1
    else:
        n_writers = 2 if requested <= 0 else max(1, min(requested, 8))
    log(f"threads       : inference=1 ({upscaler.provider}), decode=1, writers={n_writers}"
        + (f", ort_intra_op={requested}" if upscaler.provider == "CPU" and requested > 0 else ""))
    plan: list[tuple[Path, Path, Path]] = []
    for src in files:
        rel = src.relative_to(src_root)
        ext = _output_extension(src, opts.fmt)
        dst = out_root / rel.with_suffix(ext)
        if opts.suffix:
            dst = dst.with_name(f"{src.stem}{opts.suffix}{ext}")
        plan.append((src, rel, dst))

    def should_skip(dst: Path) -> bool:
        return dst.exists() and opts.skip_existing and not opts.overwrite

    def decode(path: Path):
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            im.load()
            return im

    t0 = time.perf_counter()
    lock = threading.Lock()
    counters = {"done": 0, "failed": 0}
    interrupted = False
    pending = threading.Semaphore(n_writers)   # bounds finished images kept in RAM
    reader_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="upscale-read")
    writer_pool = ThreadPoolExecutor(max_workers=n_writers, thread_name_prefix="upscale-write")

    def report_progress():
        elapsed = time.perf_counter() - t0
        finished = counters["done"] + counters["failed"]
        rate = finished / elapsed if elapsed > 0 else 0.0
        print(f"{finished}/{total} files | {rate:.1f} file/s | {elapsed:.1f}s | "
              f"threads: readers=1 processors=1 writers={n_writers}", flush=True)

    def finish(rel: Path, dst: Path, result, t_file: float):
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.suffix.lower() in (".jpg", ".jpeg"):
                result.convert("RGB").save(dst, "JPEG", quality=int(opts.jpeg_quality),
                                           subsampling=1, optimize=True)
            else:
                result.save(dst, "PNG", compress_level=4)
            with lock:
                counters["done"] += 1
                log(f"upscaled      : {rel} -> {dst.name} ({result.size[0]}x{result.size[1]}) "
                    f"in {time.perf_counter() - t_file:.2f}s")
                report_progress()
        except Exception as exc:
            with lock:
                counters["failed"] += 1
                log(f"error         : {rel}: {exc}")
                report_progress()
        finally:
            pending.release()

    def submit_decode(index: int):
        if index >= total:
            return None
        src, _rel, dst = plan[index]
        if should_skip(dst):
            return None
        return reader_pool.submit(decode, src)

    next_future = submit_decode(0)
    try:
        for index in range(total):
            if _cancelled(opts):
                interrupted = True
                log("cancel        : остановлено пользователем")
                break
            src, rel, dst = plan[index]
            cur_future = next_future
            next_future = submit_decode(index + 1)
            if should_skip(dst):
                with lock:
                    counters["done"] += 1
                    log(f"skip          : {rel}")
                    report_progress()
                continue
            pending.acquire()
            t_file = time.perf_counter()
            try:
                image = cur_future.result()
                result = upscaler.upscale_image(image, alpha_mode=opts.alpha)
                result = _post_sharpen(result, opts.sharpen)
                result = _downscale_max_side(result, opts.max_side)
            except Exception as exc:
                pending.release()
                with lock:
                    counters["failed"] += 1
                    log(f"error         : {rel}: {exc}")
                    report_progress()
                continue
            writer_pool.submit(finish, rel, dst, result, t_file)
    finally:
        if next_future is not None:
            next_future.cancel()
        writer_pool.shutdown(wait=True)
        reader_pool.shutdown(wait=True)
    elapsed = time.perf_counter() - t0
    done, failed = counters["done"], counters["failed"]
    log(f"done          : {done} ok, {failed} failed, {elapsed:.1f}s")
    return {"total": total, "done": done, "failed": failed,
            "interrupted": interrupted, "elapsed": elapsed}


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
def _benchmark_sample(sample: Path | None, input_dir: Path | None, log) -> tuple[str, "object"]:
    """Pick a real image from the input folder or synthesise a 512x512 test card."""
    from PIL import Image
    import numpy as np

    candidates: list[Path] = []
    if sample is not None:
        candidates = [Path(sample)]
    elif input_dir is not None and Path(input_dir).is_dir():
        try:
            from .pipeline import discover
            found = discover(Path(input_dir), limit=40, on_error=lambda *_: None)
            candidates = [p for p in found if p.suffix.lower() in IMAGE_EXTENSIONS]
        except Exception:
            candidates = []
    for path in candidates:
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            with Image.open(path) as im:
                im = im.convert("RGB")
                # keep benchmark fast on huge photos: cap the long side
                if max(im.size) > 768:
                    k = 768.0 / max(im.size)
                    im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))))
                return str(path), im.copy()
    # synthetic test card with gradients, edges and fine noise
    rng = np.random.default_rng(7)
    h = w = 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    arr = np.stack([
        (xx / (w - 1) * 255),
        (yy / (h - 1) * 255),
        ((np.sin(xx / 9.0) * 0.5 + 0.5) * 255),
    ], axis=-1)
    arr[128:384, 128:384] = (arr[128:384, 128:384] + 90) % 256
    arr += rng.normal(0, 8, arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return "<synthetic 512x512>", Image.fromarray(arr, "RGB")


def benchmark(model: str = DEFAULT_MODEL_ID, *, device: str = "auto", tile: int = 0,
              overlap: int = 16, threads: int = 0, sample: Path | None = None,
              input_dir: Path | None = None, repeats: int = 2, log=print) -> dict:
    """Measure model load + inference speed for the selected settings."""
    log = log or (lambda *_a, **_k: None)
    spec = MODELS_BY_ID[model]
    sample_name, image = _benchmark_sample(sample, input_dir, log)
    t0 = time.perf_counter()
    upscaler = Upscaler(spec, device=device, tile=tile, overlap=overlap, threads=threads, log=log)
    load_ms = (time.perf_counter() - t0) * 1000.0
    runs: list[float] = []
    out_size = (0, 0)
    first_ms = 0.0
    for i in range(max(1, repeats)):
        t1 = time.perf_counter()
        out = upscaler.upscale_rgb(__import__("numpy").asarray(image))
        dt = (time.perf_counter() - t1) * 1000.0
        if i == 0:
            first_ms = dt
            out_size = (int(out.shape[1]), int(out.shape[0]))
        runs.append(dt)
    avg_ms = sum(runs) / len(runs)
    in_px = image.width * image.height
    result = {
        "model": spec.id,
        "title": spec.title,
        "scale": spec.scale,
        "provider": upscaler.provider,
        "device": device,
        "tile": upscaler.tile,
        "overlap": upscaler.overlap,
        "sample": sample_name,
        "input": [image.width, image.height],
        "output": list(out_size),
        "load_ms": round(load_ms, 1),
        "first_ms": round(first_ms, 1),
        "avg_ms": round(avg_ms, 1),
        "min_ms": round(min(runs), 1),
        "runs_ms": [round(x, 1) for x in runs],
        "mpx_s": round(in_px / (avg_ms / 1000.0) / 1e6, 2) if avg_ms > 0 else 0.0,
    }
    log(f"bench         : {spec.title} ({spec.scale}×) · {upscaler.provider} · tile={upscaler.tile}")
    log(f"bench sample  : {sample_name} {image.width}x{image.height} -> "
        f"{out_size[0]}x{out_size[1]}")
    log(f"bench         : load {load_ms:.0f} ms · первый проход {first_ms:.0f} ms · "
        f"среднее {avg_ms:.0f} ms · {result['mpx_s']:.2f} Мп/с")
    print("upscale-bench: " + json.dumps(result, ensure_ascii=False), flush=True)
    return result


def describe_models() -> str:
    lines = []
    for m in MODEL_CATALOG:
        status = "установлена" if is_installed(m) else "не скачана"
        lines.append(f"{m.id:28s} {m.scale}×  {m.size_mb:5.1f} MiB  [{status}]  {'/'.join(m.tags)}")
        lines.append(f"    {m.title}: {m.description}")
    return "\n".join(lines)
