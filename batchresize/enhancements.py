"""Image enhancement filters: Dithering, Chroma Denoise, Clarity, Vibrance, Auto-Levels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


class EnhancementError(ValueError):
    pass


@dataclass(frozen=True)
class ChromaDenoiseConfig:
    enabled: bool = False
    radius: float = 0.0  # Gaussian sigma in pixels, e.g. 1.0 .. 3.0

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise EnhancementError("chroma_denoise.enabled must be a boolean")
        if not isinstance(self.radius, (int, float)) or isinstance(self.radius, bool) or self.radius < 0.0 or self.radius > 20.0:
            raise EnhancementError("chroma_denoise.radius must be a float between 0.0 and 20.0")

    def to_dict(self) -> dict:
        return {"enabled": self.enabled, "radius": round(float(self.radius), 2)}


@dataclass(frozen=True)
class ClarityConfig:
    enabled: bool = False
    amount: float = 0.0  # Strength multiplier, e.g. 0.1 .. 1.0

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise EnhancementError("clarity.enabled must be a boolean")
        if not isinstance(self.amount, (int, float)) or isinstance(self.amount, bool) or self.amount < -1.0 or self.amount > 2.0:
            raise EnhancementError("clarity.amount must be a float between -1.0 and 2.0")

    def to_dict(self) -> dict:
        return {"enabled": self.enabled, "amount": round(float(self.amount), 3)}


@dataclass(frozen=True)
class VibranceConfig:
    enabled: bool = False
    amount: float = 0.0  # Saturation boost, e.g. -1.0 .. 1.0

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise EnhancementError("vibrance.enabled must be a boolean")
        if not isinstance(self.amount, (int, float)) or isinstance(self.amount, bool) or self.amount < -1.0 or self.amount > 1.0:
            raise EnhancementError("vibrance.amount must be a float between -1.0 and 1.0")

    def to_dict(self) -> dict:
        return {"enabled": self.enabled, "amount": round(float(self.amount), 3)}


@dataclass(frozen=True)
class AutoLevelsConfig:
    enabled: bool = False
    clip_percent: float = 0.001  # Percent of shadows/highlights to clip (e.g. 0.001 = 0.1%)

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise EnhancementError("auto_levels.enabled must be a boolean")
        if not isinstance(self.clip_percent, (int, float)) or isinstance(self.clip_percent, bool) or self.clip_percent < 0.0 or self.clip_percent > 0.05:
            raise EnhancementError("auto_levels.clip_percent must be a float between 0.0 and 0.05")

    def to_dict(self) -> dict:
        return {"enabled": self.enabled, "clip_percent": round(float(self.clip_percent), 4)}


ENHANCE_PRESETS: dict[str, dict[str, Any]] = {
    "off": {
        "chroma_denoise": {"enabled": False, "radius": 0.0},
        "clarity": {"enabled": False, "amount": 0.0},
        "vibrance": {"enabled": False, "amount": 0.0},
        "auto_levels": {"enabled": False, "clip_percent": 0.001},
    },
    "portrait": {
        "chroma_denoise": {"enabled": True, "radius": 1.2},
        "clarity": {"enabled": True, "amount": 0.15},
        "vibrance": {"enabled": True, "amount": 0.12},
        "auto_levels": {"enabled": False, "clip_percent": 0.001},
    },
    "landscape": {
        "chroma_denoise": {"enabled": False, "radius": 0.0},
        "clarity": {"enabled": True, "amount": 0.35},
        "vibrance": {"enabled": True, "amount": 0.25},
        "auto_levels": {"enabled": True, "clip_percent": 0.001},
    },
    "product": {
        "chroma_denoise": {"enabled": False, "radius": 0.0},
        "clarity": {"enabled": True, "amount": 0.20},
        "vibrance": {"enabled": False, "amount": 0.0},
        "auto_levels": {"enabled": True, "clip_percent": 0.001},
    },
    "web_punchy": {
        "chroma_denoise": {"enabled": False, "radius": 0.0},
        "clarity": {"enabled": True, "amount": 0.22},
        "vibrance": {"enabled": True, "amount": 0.18},
        "auto_levels": {"enabled": False, "clip_percent": 0.001},
    },
}


@dataclass(frozen=True)
class EnhanceConfig:
    dither: bool = True
    preset: str = "off"
    chroma_denoise: ChromaDenoiseConfig = field(default_factory=ChromaDenoiseConfig)
    clarity: ClarityConfig = field(default_factory=ClarityConfig)
    vibrance: VibranceConfig = field(default_factory=VibranceConfig)
    auto_levels: AutoLevelsConfig = field(default_factory=AutoLevelsConfig)

    def to_dict(self) -> dict:
        return {
            "dither": self.dither,
            "preset": self.preset,
            "chroma_denoise": self.chroma_denoise.to_dict(),
            "clarity": self.clarity.to_dict(),
            "vibrance": self.vibrance.to_dict(),
            "auto_levels": self.auto_levels.to_dict(),
        }

    @property
    def has_any_active(self) -> bool:
        return (
            self.chroma_denoise.enabled
            or self.clarity.enabled
            or self.vibrance.enabled
            or self.auto_levels.enabled
        )

    @classmethod
    def from_preset(cls, preset_name: str, dither: bool = True) -> EnhanceConfig:
        if preset_name not in ENHANCE_PRESETS:
            raise EnhancementError(f"unknown enhance preset {preset_name!r}; choose from {tuple(ENHANCE_PRESETS.keys())}")
        p = ENHANCE_PRESETS[preset_name]
        return cls(
            dither=dither,
            preset=preset_name,
            chroma_denoise=ChromaDenoiseConfig(**p["chroma_denoise"]),
            clarity=ClarityConfig(**p["clarity"]),
            vibrance=VibranceConfig(**p["vibrance"]),
            auto_levels=AutoLevelsConfig(**p["auto_levels"]),
        )


def parse_enhancements(
    preset: str | None = None,
    dither: bool = True,
    chroma_denoise_preset: str | None = None,
    chroma_denoise_radius: float | None = None,
    clarity_preset: str | None = None,
    clarity_amount: float | None = None,
    vibrance_amount: float | None = None,
    auto_levels: bool | None = None,
    auto_levels_clip: float | None = None,
) -> EnhanceConfig:
    """Build EnhanceConfig from preset and explicit override arguments."""
    if preset in (None, "", "off"):
        base = EnhanceConfig.from_preset("off", dither=dither)
    elif preset == "custom":
        # Saved custom configurations round-trip through to_dict() with
        # preset="custom"; their parameters live in the explicit overrides.
        base = EnhanceConfig(dither=dither, preset="custom")
    else:
        base = EnhanceConfig.from_preset(preset, dither=dither)

    # Chroma denoise overrides
    cd_enabled = base.chroma_denoise.enabled
    cd_radius = base.chroma_denoise.radius
    if chroma_denoise_preset is not None:
        if chroma_denoise_preset == "off":
            cd_enabled, cd_radius = False, 0.0
        elif chroma_denoise_preset == "weak":
            cd_enabled, cd_radius = True, 1.0
        elif chroma_denoise_preset == "standard":
            cd_enabled, cd_radius = True, 1.8
        elif chroma_denoise_preset == "strong":
            cd_enabled, cd_radius = True, 2.8
        else:
            raise EnhancementError(f"unknown chroma denoise preset {chroma_denoise_preset!r}")
    if chroma_denoise_radius is not None:
        cd_enabled = chroma_denoise_radius > 0.0
        cd_radius = float(chroma_denoise_radius)

    # Clarity overrides
    cl_enabled = base.clarity.enabled
    cl_amount = base.clarity.amount
    if clarity_preset is not None:
        if clarity_preset == "off":
            cl_enabled, cl_amount = False, 0.0
        elif clarity_preset == "weak":
            cl_enabled, cl_amount = True, 0.15
        elif clarity_preset == "standard":
            cl_enabled, cl_amount = True, 0.28
        elif clarity_preset == "strong":
            cl_enabled, cl_amount = True, 0.45
        else:
            raise EnhancementError(f"unknown clarity preset {clarity_preset!r}")
    if clarity_amount is not None:
        cl_enabled = abs(float(clarity_amount)) > 0.001
        cl_amount = float(clarity_amount)

    # Vibrance override
    vb_enabled = base.vibrance.enabled
    vb_amount = base.vibrance.amount
    if vibrance_amount is not None:
        vb_enabled = abs(float(vibrance_amount)) > 0.001
        vb_amount = float(vibrance_amount)

    # Auto levels override
    al_enabled = base.auto_levels.enabled
    al_clip = base.auto_levels.clip_percent
    if auto_levels is not None:
        al_enabled = bool(auto_levels)
    if auto_levels_clip is not None:
        al_clip = float(auto_levels_clip)

    return EnhanceConfig(
        dither=dither,
        preset=preset or "custom",
        chroma_denoise=ChromaDenoiseConfig(enabled=cd_enabled, radius=cd_radius),
        clarity=ClarityConfig(enabled=cl_enabled, amount=cl_amount),
        vibrance=VibranceConfig(enabled=vb_enabled, amount=vb_amount),
        auto_levels=AutoLevelsConfig(enabled=al_enabled, clip_percent=al_clip),
    )


_DEFAULT_GPU_ENGINE = None


def _get_gpu_engine():
    global _DEFAULT_GPU_ENGINE
    if _DEFAULT_GPU_ENGINE is None:
        from .gpu_backend import GpuEngine
        _DEFAULT_GPU_ENGINE = GpuEngine()
    return _DEFAULT_GPU_ENGINE


def apply_chroma_denoise(img, radius: float = 1.8, is_bgr: bool = True):
    """Denoise chrominance channels (Cb/Cr) leaving luminance (Y) sharpness untouched.

    Supports both CuPy (GPU) and NumPy (CPU) arrays.
    """
    if radius <= 0.0:
        return img
    is_gpu = getattr(img, "__cuda_array_interface__", None) is not None
    if is_gpu:
        return _get_gpu_engine().apply_chroma_denoise(img, radius=radius)

    import numpy as np
    if img.ndim != 3 or img.shape[2] not in (3, 4):
        return img
    import cv2
    import math

    channels = img.shape[2]
    if is_bgr:
        b = img[:, :, 0].astype(np.float32)
        g = img[:, :, 1].astype(np.float32)
        r = img[:, :, 2].astype(np.float32)
    else:
        r = img[:, :, 0].astype(np.float32)
        g = img[:, :, 1].astype(np.float32)
        b = img[:, :, 2].astype(np.float32)

    y_val = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr =  0.5 * r - 0.418688 * g - 0.081312 * b

    ksize = int(math.ceil(radius * 3.0)) * 2 + 1
    cb_blur = cv2.GaussianBlur(cb, (ksize, ksize), radius, radius, borderType=cv2.BORDER_REFLECT_101)
    cr_blur = cv2.GaussianBlur(cr, (ksize, ksize), radius, radius, borderType=cv2.BORDER_REFLECT_101)

    r_new = y_val + 1.402 * cr_blur
    g_new = y_val - 0.344136 * cb_blur - 0.714136 * cr_blur
    b_new = y_val + 1.772 * cb_blur

    y_rec = 0.299 * r_new + 0.587 * g_new + 0.114 * b_new
    dy = y_val - y_rec
    r_new += dy
    g_new += dy
    b_new += dy

    r_out = np.clip(np.round(r_new), 0, 255).astype(np.uint8)
    g_out = np.clip(np.round(g_new), 0, 255).astype(np.uint8)
    b_out = np.clip(np.round(b_new), 0, 255).astype(np.uint8)

    if is_bgr:
        out = np.dstack([b_out, g_out, r_out])
    else:
        out = np.dstack([r_out, g_out, b_out])

    if channels == 4:
        out = np.dstack([out, img[:, :, 3]])
    return out


def apply_vibrance(img, amount: float = 0.20, is_bgr: bool = True):
    """Boost muted colors with analytical skin tone protection in Cb/Cr space.

    Supports both CuPy (GPU) and NumPy (CPU) arrays.
    """
    if abs(amount) < 0.001:
        return img
    is_gpu = getattr(img, "__cuda_array_interface__", None) is not None
    if is_gpu:
        return _get_gpu_engine().apply_vibrance(img, amount=amount)

    import numpy as np
    if img.ndim != 3 or img.shape[2] not in (3, 4):
        return img

    channels = img.shape[2]
    if is_bgr:
        b = img[:, :, 0].astype(np.float32)
        g = img[:, :, 1].astype(np.float32)
        r = img[:, :, 2].astype(np.float32)
    else:
        r = img[:, :, 0].astype(np.float32)
        g = img[:, :, 1].astype(np.float32)
        b = img[:, :, 2].astype(np.float32)

    max_c = np.maximum(r, np.maximum(g, b))
    min_c = np.minimum(r, np.minimum(g, b))
    sat = (max_c - min_c) / (max_c + 0.001)

    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr =  0.5 * r - 0.418688 * g - 0.081312 * b + 128.0

    d_cb = (cb - 108.0) * (1.0 / 18.0)
    d_cr = (cr - 152.0) * (1.0 / 16.0)
    d_sq = d_cb * d_cb + d_cr * d_cr
    skin_weight = np.where(d_sq < 4.0, np.exp(-d_sq), 0.0)

    boost = amount * (1.0 - sat) * (1.0 - 0.85 * skin_weight)

    r_out = np.clip(np.round(y + (r - y) * (1.0 + boost)), 0, 255).astype(np.uint8)
    g_out = np.clip(np.round(y + (g - y) * (1.0 + boost)), 0, 255).astype(np.uint8)
    b_out = np.clip(np.round(y + (b - y) * (1.0 + boost)), 0, 255).astype(np.uint8)

    if is_bgr:
        out = np.dstack([b_out, g_out, r_out])
    else:
        out = np.dstack([r_out, g_out, b_out])

    if channels == 4:
        out = np.dstack([out, img[:, :, 3]])
    return out


def apply_clarity(img, amount: float = 0.28, radius: float = 4.0, is_bgr: bool = True):
    """Enhance local microcontrast via 4x downscaled lowpass pyramid and S-curve.

    Supports both CuPy (GPU) and NumPy (CPU) arrays.
    """
    if abs(amount) < 0.001:
        return img
    is_gpu = getattr(img, "__cuda_array_interface__", None) is not None
    if is_gpu:
        return _get_gpu_engine().apply_clarity(img, amount=amount, radius=radius)

    import numpy as np
    if img.ndim != 3 or img.shape[2] not in (3, 4):
        return img
    import cv2
    import math

    channels = img.shape[2]
    h, w = img.shape[:2]
    if is_bgr:
        b = img[:, :, 0].astype(np.float32)
        g = img[:, :, 1].astype(np.float32)
        r = img[:, :, 2].astype(np.float32)
    else:
        r = img[:, :, 0].astype(np.float32)
        g = img[:, :, 1].astype(np.float32)
        b = img[:, :, 2].astype(np.float32)

    y = 0.299 * r + 0.587 * g + 0.114 * b

    lw, lh = max(1, (w + 3) // 4), max(1, (h + 3) // 4)
    y_low = cv2.resize(y, (lw, lh), interpolation=cv2.INTER_AREA)

    ksize = int(math.ceil(radius * 3.0)) * 2 + 1
    y_blur = cv2.GaussianBlur(y_low, (ksize, ksize), radius, radius, borderType=cv2.BORDER_REFLECT_101)

    y_low_full = cv2.resize(y_blur, (w, h), interpolation=cv2.INTER_LINEAR)

    diff = y - y_low_full
    diff_boost = (diff / (1.0 + np.abs(diff) / 64.0)) * amount

    shadow_weight = np.clip(y / 20.0, 0.0, 1.0)
    highlight_weight = np.clip((255.0 - y) / 20.0, 0.0, 1.0)
    delta = diff_boost * (shadow_weight * highlight_weight)

    r_out = np.clip(np.round(r + delta), 0, 255).astype(np.uint8)
    g_out = np.clip(np.round(g + delta), 0, 255).astype(np.uint8)
    b_out = np.clip(np.round(b + delta), 0, 255).astype(np.uint8)

    if is_bgr:
        out = np.dstack([b_out, g_out, r_out])
    else:
        out = np.dstack([r_out, g_out, b_out])

    if channels == 4:
        out = np.dstack([out, img[:, :, 3]])
    return out


def apply_auto_levels(img, clip_percent: float = 0.001, is_bgr: bool = True):
    """Expand dynamic range via luminance histogram analysis and adaptive LUT.

    Supports both CuPy (GPU) and NumPy (CPU) arrays.
    """
    is_gpu = getattr(img, "__cuda_array_interface__", None) is not None
    if is_gpu:
        return _get_gpu_engine().apply_auto_levels(img, clip_percent=clip_percent)

    import numpy as np
    if img.ndim != 3 or img.shape[2] not in (3, 4):
        return img
    import cv2

    channels = img.shape[2]
    if is_bgr:
        b = img[:, :, 0].astype(np.float32)
        g = img[:, :, 1].astype(np.float32)
        r = img[:, :, 2].astype(np.float32)
    else:
        r = img[:, :, 0].astype(np.float32)
        g = img[:, :, 1].astype(np.float32)
        b = img[:, :, 2].astype(np.float32)

    y = (0.299 * r + 0.587 * g + 0.114 * b).astype(np.uint8)

    # 64-bin histogram to mirror GPU kernel
    hist, _ = np.histogram(y, bins=64, range=(0, 256))
    cdf = np.cumsum(hist)
    npix = y.size
    t_low = int(npix * clip_percent)
    t_high = int(npix * (1.0 - clip_percent))
    bin_low = int(np.searchsorted(cdf, t_low))
    bin_high = int(np.searchsorted(cdf, t_high))
    p_low = float(bin_low * 4)
    p_high = float(min(255, bin_high * 4 + 3))

    if (p_high - p_low) < 235.0 and (p_high > p_low):
        scale = 255.0 / (p_high - p_low)
        lut = np.clip(np.round((np.arange(256, dtype=np.float32) - p_low) * scale), 0, 255).astype(np.uint8)
        if channels == 4:
            rgb = cv2.LUT(img[:, :, :3], lut)
            return np.dstack([rgb, img[:, :, 3]])
        else:
            return cv2.LUT(img, lut)
    return img

