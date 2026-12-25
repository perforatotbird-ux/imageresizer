"""Output sharpening (Unsharp Mask) on luminance.

Performs Unsharp Mask on the Y (luminance) channel in YCrCb color space to
enhance edge sharpness without introducing color fringing (chromatic halos).
Thresholding prevents amplification of flat sensor noise, and hard clipping
prevents arithmetic overflow.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

SHARPEN_PRESETS = {
    "off": {"enabled": False, "amount": 0.0, "radius": 0.0, "threshold": 0},
    "weak": {"enabled": True, "amount": 0.6, "radius": 0.8, "threshold": 2},
    "standard": {"enabled": True, "amount": 1.2, "radius": 1.0, "threshold": 2},
}


class SharpenError(ValueError):
    pass


@dataclass(frozen=True)
class SharpenConfig:
    enabled: bool = False
    preset: str = "off"
    amount: float = 0.0
    radius: float = 0.0
    threshold: int = 0

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise SharpenError("sharpen.enabled must be a boolean")
        if self.preset not in ("off", "weak", "standard", "custom"):
            raise SharpenError(f"unknown sharpen preset {self.preset!r}")
        if not isinstance(self.amount, (int, float)) or isinstance(self.amount, bool) or self.amount < 0.0 or self.amount > 10.0:
            raise SharpenError("sharpen.amount must be between 0.0 and 10.0")
        if not isinstance(self.radius, (int, float)) or isinstance(self.radius, bool) or self.radius < 0.0 or self.radius > 20.0:
            raise SharpenError("sharpen.radius must be between 0.0 and 20.0")
        if not isinstance(self.threshold, int) or isinstance(self.threshold, bool) or self.threshold < 0 or self.threshold > 255:
            raise SharpenError("sharpen.threshold must be an integer between 0 and 255")

    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "preset": self.preset,
            "amount": round(float(self.amount), 3),
            "radius": round(float(self.radius), 3),
            "threshold": int(self.threshold),
        }

    @classmethod
    def from_preset(cls, preset: str) -> "SharpenConfig":
        if preset not in SHARPEN_PRESETS:
            raise SharpenError(f"unknown sharpen preset {preset!r}; choose from {tuple(SHARPEN_PRESETS.keys())}")
        data = SHARPEN_PRESETS[preset]
        return cls(enabled=data["enabled"], preset=preset,
                   amount=data["amount"], radius=data["radius"],
                   threshold=data["threshold"])

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SharpenConfig":
        if not isinstance(data, (dict, Mapping)):
            raise SharpenError("sharpen config must be a dictionary")
        preset = str(data.get("preset", "custom"))
        if preset in SHARPEN_PRESETS and not any(k in data for k in ("amount", "radius", "threshold")):
            return cls.from_preset(preset)
        enabled = bool(data.get("enabled", False))
        amount = float(data.get("amount", 1.0 if enabled else 0.0))
        radius = float(data.get("radius", 1.0 if enabled else 0.0))
        threshold = int(data.get("threshold", 0))
        return cls(enabled=enabled, preset=preset if preset in ("off", "weak", "standard") else "custom",
                   amount=amount, radius=radius, threshold=threshold)


def parse_sharpen(spec: Any) -> SharpenConfig:
    if spec is None or spec is False or spec == "off":
        return SharpenConfig(enabled=False, preset="off")
    if spec is True:
        return SharpenConfig.from_preset("standard")
    if isinstance(spec, str):
        if spec in SHARPEN_PRESETS:
            return SharpenConfig.from_preset(spec)
        raise SharpenError(f"unknown sharpen preset {spec!r}; choose from {tuple(SHARPEN_PRESETS.keys())}")
    if isinstance(spec, SharpenConfig):
        return spec
    if isinstance(spec, (dict, Mapping)):
        return SharpenConfig.from_dict(spec)
    raise SharpenError(f"invalid sharpen specification {spec!r}")


_GPU_SHARPEN_MODULE = None
_GPU_KERNEL_CACHE: dict = {}


def _get_gpu_sharpen_module():
    global _GPU_SHARPEN_MODULE
    if _GPU_SHARPEN_MODULE is None:
        import cupy as cp

        cuda_src = r"""
        __device__ inline int reflect101(int i, int n) {
            if (n <= 1) return 0;
            while (i < 0 || i >= n) {
                if (i < 0) i = -i;
                if (i >= n) i = 2 * n - 2 - i;
            }
            return i;
        }

        extern "C" __global__
        void rgb_to_y_and_gauss_h(
            const unsigned char* __restrict__ rgb_in,
            float* __restrict__ y_orig,
            float* __restrict__ blur_h,
            const float* __restrict__ weights,
            int half, int w, int h, int channels
        ) {
            int x = blockIdx.x * blockDim.x + threadIdx.x;
            int y = blockIdx.y * blockDim.y + threadIdx.y;
            if (x >= w || y >= h) return;

            int center_idx = (y * w + x) * channels;
            int r0 = rgb_in[center_idx];
            int g0 = rgb_in[center_idx + 1];
            int b0 = rgb_in[center_idx + 2];
            int y0 = (r0 * 4899 + g0 * 9617 + b0 * 1868 + 8192) >> 14;
            y_orig[y * w + x] = (float)y0;

            float sum = 0.0f;
            for (int k = -half; k <= half; ++k) {
                int sx = reflect101(x + k, w);
                int idx = (y * w + sx) * channels;
                int r = rgb_in[idx];
                int g = rgb_in[idx + 1];
                int b = rgb_in[idx + 2];
                int yk = (r * 4899 + g * 9617 + b * 1868 + 8192) >> 14;
                sum += (float)yk * weights[k + half];
            }
            blur_h[y * w + x] = sum;
        }

        extern "C" __global__
        void unsharp_v_and_apply(
            const unsigned char* __restrict__ rgb_in,
            const float* __restrict__ y_orig,
            const float* __restrict__ blur_h,
            unsigned char* __restrict__ rgb_out,
            const float* __restrict__ weights,
            int half, int w, int h, int channels,
            float amount, float threshold
        ) {
            int x = blockIdx.x * blockDim.x + threadIdx.x;
            int y = blockIdx.y * blockDim.y + threadIdx.y;
            if (x >= w || y >= h) return;

            float blur = 0.0f;
            for (int k = -half; k <= half; ++k) {
                int sy = reflect101(y + k, h);
                blur += blur_h[sy * w + x] * weights[k + half];
            }

            float y_val = y_orig[y * w + x];
            float diff = y_val - blur;
            if (fabsf(diff) < threshold) {
                diff = 0.0f;
            }
            float sharp_y = fminf(fmaxf(y_val + amount * diff + 0.5f, 0.0f), 255.0f);
            int delta = (int)sharp_y - (int)y_val;

            int idx = (y * w + x) * channels;
            int r = (int)rgb_in[idx] + delta;
            int g = (int)rgb_in[idx + 1] + delta;
            int b = (int)rgb_in[idx + 2] + delta;

            rgb_out[idx]     = (unsigned char)min(max(r, 0), 255);
            rgb_out[idx + 1] = (unsigned char)min(max(g, 0), 255);
            rgb_out[idx + 2] = (unsigned char)min(max(b, 0), 255);
            if (channels == 4) {
                rgb_out[idx + 3] = rgb_in[idx + 3];
            }
        }
        """
        _GPU_SHARPEN_MODULE = cp.RawModule(code=cuda_src)
    return _GPU_SHARPEN_MODULE


def _get_gpu_weights(radius: float):
    global _GPU_KERNEL_CACHE
    key = round(float(radius), 4)
    if key in _GPU_KERNEL_CACHE:
        return _GPU_KERNEL_CACHE[key]
    import cupy as cp

    ksize = int(math.ceil(radius * 3.0)) * 2 + 1
    weights = cv2.getGaussianKernel(ksize, radius, cv2.CV_32F).flatten()
    w_gpu = cp.asarray(weights, dtype=cp.float32)
    half = ksize // 2
    res = (w_gpu, half)
    _GPU_KERNEL_CACHE[key] = res
    return res


def _apply_sharpen_gpu(img, config: SharpenConfig):
    import cupy as cp

    if img.ndim != 3 or img.shape[2] not in (3, 4) or img.dtype != cp.uint8:
        raise ValueError("apply_sharpen requires uint8 image with three or four channels")

    h, w, channels = img.shape
    mod = _get_gpu_sharpen_module()
    k_pass1 = mod.get_function("rgb_to_y_and_gauss_h")
    k_pass2 = mod.get_function("unsharp_v_and_apply")
    w_gpu, half = _get_gpu_weights(config.radius)

    y_orig = cp.empty((h, w), dtype=cp.float32)
    blur_h = cp.empty((h, w), dtype=cp.float32)
    out = cp.empty_like(img)

    threads = (16, 16)
    grid = ((w + 15) // 16, (h + 15) // 16)

    k_pass1(grid, threads, (img, y_orig, blur_h, w_gpu, np.int32(half), np.int32(w), np.int32(h), np.int32(channels)))
    k_pass2(grid, threads, (img, y_orig, blur_h, out, w_gpu, np.int32(half), np.int32(w), np.int32(h), np.int32(channels), np.float32(config.amount), np.float32(config.threshold)))
    return out


def apply_sharpen(img, config: SharpenConfig):
    """Apply Unsharp Mask on the luminance (Y) channel of a BGR/RGB uint8 image.

    Supports both NumPy (CPU) and CuPy (GPU) arrays.
    For CuPy arrays, executes entirely in VRAM via custom CUDA kernels.
    Returns the sharpened image (or original if disabled).
    """
    if not config.enabled or config.amount <= 0.0 or config.radius <= 0.0:
        return img
    if cv2 is None:
        raise RuntimeError("opencv is required for output sharpening")

    is_gpu = getattr(img, "__cuda_array_interface__", None) is not None
    if is_gpu:
        try:
            return _apply_sharpen_gpu(img, config)
        except Exception:
            pass

    host_img = img.get() if is_gpu else img

    if host_img.ndim != 3 or host_img.shape[2] != 3 or host_img.dtype != np.uint8:
        raise ValueError("apply_sharpen requires uint8 image with three channels")

    # If from CuPy (GPU), array is RGB; on CPU OpenCV it is BGR
    if is_gpu:
        ycrcb = cv2.cvtColor(host_img, cv2.COLOR_RGB2YCrCb)
    else:
        ycrcb = cv2.cvtColor(host_img, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32)

    # Compute Gaussian blur kernel size from sigma/radius
    ksize = int(math.ceil(config.radius * 3.0)) * 2 + 1
    blur = cv2.GaussianBlur(y, (ksize, ksize), config.radius, config.radius)

    # High-frequency difference
    diff = y - blur

    # Tonal difference threshold: suppress noise amplification in flat areas
    if config.threshold > 0:
        diff = np.where(np.abs(diff) >= float(config.threshold), diff, 0.0)

    # Apply sharpening and clip strictly to [0, 255]
    sharp_y = np.clip(y + config.amount * diff + 0.5, 0.0, 255.0).astype(np.uint8)

    # Recombine with untouched chrominance channels (zero color fringing)
    ycrcb[:, :, 0] = sharp_y
    if is_gpu:
        res = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
        import cupy as cp
        return cp.asarray(res)
    else:
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
