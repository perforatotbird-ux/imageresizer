"""Color management, color policies, linear-light conversions, and alpha operations."""

from __future__ import annotations

import io
import threading
from typing import Optional, Tuple
import numpy as np
from PIL import Image, ImageCms

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

COLOR_POLICY_PRESERVE = "preserve_rgb"
COLOR_POLICY_SRGB = "web_srgb"
SUPPORTED_COLOR_POLICIES = {
    "preserve_rgb",
    "preserve",
    "web_srgb",
    "srgb",
}

# Pre-created sRGB ICC profile bytes (standard IEC 61966-2-1)
_srgb_profile_obj = ImageCms.createProfile("sRGB")
SRGB_ICC_BYTES: bytes = ImageCms.ImageCmsProfile(_srgb_profile_obj).tobytes()

# Precalculated LUT for linear float32 [0.0..1.0] -> sRGB [0..255]
_lin_grid = np.linspace(0.0, 1.0, 65536, dtype=np.float32)
_LINEAR_TO_SRGB_255_LUT: np.ndarray = np.where(
    _lin_grid <= 0.0031308,
    _lin_grid * 12.92,
    1.055 * np.power(np.maximum(_lin_grid, 0.0031308), 1.0 / 2.4) - 0.055,
).astype(np.float32) * 255.0
_LINEAR_TO_SRGB_U8_LUT: np.ndarray = np.clip(
    np.round(_LINEAR_TO_SRGB_255_LUT), 0.0, 255.0
).astype(np.uint8)

_CMS_TRANSFORM_CACHE: dict[tuple[bytes, str], object] = {}
_CMS_CACHE_LOCK = threading.Lock()
_DISPLAY_P3_TO_SRGB_M = np.array(
    [
        [1.2249, -0.2249, 0.0],
        [-0.0420, 1.0420, 0.0],
        [-0.0197, -0.0786, 1.0983],
    ],
    dtype=np.float32,
)
# Precalculated LUT for sRGB uint8 [0..255] -> linear float32 [0.0..1.0]
_c = np.arange(256, dtype=np.float32) / 255.0
SRGB_TO_LINEAR_LUT: np.ndarray = np.where(
    _c <= 0.04045,
    _c / 12.92,
    np.power((_c + 0.055) / 1.055, 2.4),
).astype(np.float32)


def canonical_color_policy(policy: str) -> str:
    """Normalize color policy name to canonical form."""
    p = str(policy).strip().lower()
    if p in ("preserve", "preserve_rgb"):
        return COLOR_POLICY_PRESERVE
    if p in ("srgb", "web_srgb"):
        return COLOR_POLICY_SRGB
    raise ValueError(f"unknown color policy: {policy!r} (must be 'preserve_rgb' or 'web_srgb')")


def is_valid_icc(icc_bytes: Optional[bytes]) -> bool:
    """Check if the provided bytes represent a valid, parseable ICC profile."""
    if not icc_bytes:
        return False
    try:
        ImageCms.getOpenProfile(io.BytesIO(icc_bytes))
        return True
    except Exception:
        return False


def get_icc_color_space(icc_bytes: bytes) -> str:
    """Get color space name from ICC profile (e.g. 'RGB', 'CMYK', 'GRAY')."""
    profile = ImageCms.getOpenProfile(io.BytesIO(icc_bytes))
    return str(profile.profile.xcolor_space).strip()


_ICC_KIND_CACHE: dict[bytes, str] = {}


def get_icc_profile_kind(icc_bytes: Optional[bytes]) -> str:
    """Classify ICC profile into 'srgb', 'display_p3', 'adobe_rgb', or 'other'.

    Untagged images (None or empty) default to 'srgb'. Results are cached by bytes.
    """
    if not icc_bytes:
        return "srgb"
    if icc_bytes == SRGB_ICC_BYTES:
        return "srgb"
    res = _ICC_KIND_CACHE.get(icc_bytes)
    if res is not None:
        return res
    try:
        profile = ImageCms.getOpenProfile(io.BytesIO(icc_bytes))
        desc = str(ImageCms.getProfileDescription(profile) or "").strip().lower()
        model = str(ImageCms.getProfileModel(profile) or "").strip().lower()
        combined = f"{desc} {model}"
        if "srgb" in combined or "iec61966" in combined:
            res = "srgb"
        elif "display p3" in combined or "p3" in combined:
            res = "display_p3"
        elif "adobe rgb" in combined or "adobergb" in combined:
            res = "adobe_rgb"
        else:
            space = str(profile.profile.xcolor_space).strip().upper()
            if space == "RGB" and "srgb" in str(profile.profile.profile_description or "").lower():
                res = "srgb"
            else:
                res = "other"
    except Exception:
        res = "other"
    if len(_ICC_KIND_CACHE) < 512:
        _ICC_KIND_CACHE[icc_bytes] = res
    return res


def srgb_to_linear(arr: np.ndarray) -> np.ndarray:
    """Convert sRGB array (uint8 or float32 [0.0..1.0]) to linear float32 [0.0..1.0]."""
    if arr.dtype == np.uint8:
        if cv2 is not None:
            return cv2.LUT(arr, SRGB_TO_LINEAR_LUT)
        return SRGB_TO_LINEAR_LUT[arr]
    arr_f = np.clip(arr.astype(np.float32), 0.0, 1.0)
    return np.where(
        arr_f <= 0.04045,
        arr_f / 12.92,
        np.power((arr_f + 0.055) / 1.055, 2.4),
    ).astype(np.float32)


def linear_to_srgb(arr: np.ndarray, dither: bool = False) -> np.ndarray:
    """Convert linear float32 [0.0..1.0] to sRGB uint8 [0..255] with optional TPDF dither."""
    idx = np.clip(np.rint(np.clip(arr, 0.0, 1.0) * 65535.0), 0, 65535).astype(np.int32)
    if not dither:
        return _LINEAR_TO_SRGB_U8_LUT[idx]
    val = _LINEAR_TO_SRGB_255_LUT[idx]
    # Triangular PDF (TPDF) dither: (u1 + u2 - 1.0) with zero mean E[d] = 0.0
    # Prevents quantization banding when converting high bit depth/linear to 8-bit sRGB.
    rng = np.random.Generator(np.random.SFC64())
    noise = rng.random(val.shape, dtype=np.float32) + rng.random(val.shape, dtype=np.float32) - 1.0
    return np.clip(np.rint(val + noise), 0.0, 255.0).astype(np.uint8)


def premultiply_alpha(rgba_float: np.ndarray) -> np.ndarray:
    """Premultiply RGB by alpha in float32 space [0.0..1.0]."""
    out = np.empty_like(rgba_float, dtype=np.float32)
    alpha = rgba_float[:, :, 3:4]
    out[:, :, :3] = rgba_float[:, :, :3] * alpha
    out[:, :, 3:4] = alpha
    return out


def unpremultiply_alpha(rgba_premul: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Safely unpremultiply RGB from alpha."""
    alpha = np.clip(rgba_premul[:, :, 3:4], 0.0, 1.0)
    safe_alpha = np.where(alpha > eps, alpha, 1.0)
    rgb = np.where(alpha > eps, rgba_premul[:, :, :3] / safe_alpha, 0.0)
    out = np.empty_like(rgba_premul, dtype=np.float32)
    out[:, :, :3] = np.clip(rgb, 0.0, 1.0)
    out[:, :, 3:4] = alpha
    return out


def composite_linear_bg(
    rgba_premul: np.ndarray,
    bg_rgb_uint8: tuple[int, int, int],
    is_premultiplied: bool = True,
) -> np.ndarray:
    """Composite RGBA onto background in linear light space.
    
    Returns RGB float32 in [0.0..1.0].
    """
    bg_arr = np.array([bg_rgb_uint8[0], bg_rgb_uint8[1], bg_rgb_uint8[2]], dtype=np.uint8)
    bg_lin = SRGB_TO_LINEAR_LUT[bg_arr]
    alpha = np.clip(rgba_premul[:, :, 3:4], 0.0, 1.0)
    if is_premultiplied:
        rgb_term = rgba_premul[:, :, :3]
    else:
        rgb_term = rgba_premul[:, :, :3] * alpha
    out = rgb_term + bg_lin[None, None, :] * (1.0 - alpha)
    return np.clip(out, 0.0, 1.0)


def _apply_icc_to_srgb(im: Image.Image, icc_raw: bytes, src_profile) -> Image.Image:
    """Convert image using a cached LittleCMS transform to sRGB."""
    colour = im.convert("L") if im.mode == "LA" else (
        im.convert("RGB") if im.mode in ("RGB", "RGBA") else im
    )
    key = (icc_raw, colour.mode)
    with _CMS_CACHE_LOCK:
        transform = _CMS_TRANSFORM_CACHE.get(key)
    if transform is None:
        transform = ImageCms.buildTransform(
            src_profile, _srgb_profile_obj, colour.mode, "RGB"
        )
        with _CMS_CACHE_LOCK:
            if len(_CMS_TRANSFORM_CACHE) >= 64:
                _CMS_TRANSFORM_CACHE.clear()
            _CMS_TRANSFORM_CACHE[key] = transform
    return ImageCms.applyTransform(colour, transform)


def decode_and_manage_color(
    data: bytes,
    policy: str = COLOR_POLICY_PRESERVE,
    keep_icc: bool = True,
) -> Tuple[np.ndarray, bool, Optional[bytes]]:
    """Decode image data and manage color profile according to policy.

    Returns:
        (image_rgb_or_rgba_uint8, has_alpha, output_icc_bytes)
    """
    canonical_policy = canonical_color_policy(policy)

    with Image.open(io.BytesIO(data)) as im:
        im.load()
        has_alpha = "A" in im.getbands() or "transparency" in im.info
        alpha = None
        if has_alpha:
            alpha = im.convert("RGBA").getchannel("A")

        icc_raw = im.info.get("icc_profile")
        if isinstance(icc_raw, str):
            icc_raw = icc_raw.encode("latin-1", "ignore")

        src_profile = None
        if icc_raw:
            try:
                src_profile = ImageCms.getOpenProfile(io.BytesIO(icc_raw))
            except Exception as exc:
                raise ValueError(
                    f"cannot parse source ICC profile safely: corrupt profile ({exc})"
                ) from exc

        if canonical_policy == COLOR_POLICY_SRGB:
            if src_profile is not None:
                kind = get_icc_profile_kind(icc_raw)
                if kind == "srgb" and im.mode in ("RGB", "RGBA"):
                    im = im.convert("RGB")
                elif kind == "display_p3" and im.mode in ("RGB", "RGBA"):
                    rgb_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                    lin = srgb_to_linear(rgb_arr)
                    srgb_arr = linear_to_srgb(lin @ _DISPLAY_P3_TO_SRGB_M.T, dither=False)
                    if alpha is not None:
                        rgba = np.empty((srgb_arr.shape[0], srgb_arr.shape[1], 4), dtype=np.uint8)
                        rgba[:, :, :3] = srgb_arr
                        rgba[:, :, 3] = np.asarray(alpha, dtype=np.uint8)
                        return rgba, True, (SRGB_ICC_BYTES if keep_icc else None)
                    return np.ascontiguousarray(srgb_arr), False, (SRGB_ICC_BYTES if keep_icc else None)
                else:
                    im = _apply_icc_to_srgb(im, icc_raw, src_profile)
            elif im.mode in ("CMYK", "YCbCr"):
                im = im.convert("RGB")
            elif im.mode.startswith("I;16"):
                arr = np.asarray(im, dtype=np.float32)
                arr = np.clip(arr / 257.0, 0, 255).round().astype(np.uint8)
                im = Image.fromarray(np.repeat(arr[:, :, None], 3, axis=2))
            elif im.mode in ("I", "F"):
                arr = np.clip(np.asarray(im, dtype=np.float32), 0, 255).astype(np.uint8)
                im = Image.fromarray(np.repeat(arr[:, :, None], 3, axis=2))
            else:
                im = im.convert("RGB")

            output_icc = SRGB_ICC_BYTES if keep_icc else None

        else:
            # COLOR_POLICY_PRESERVE
            if src_profile is not None:
                space = str(src_profile.profile.xcolor_space).strip()
                if space == "RGB" and im.mode in ("RGB", "RGBA", "P"):
                    # Preserve original RGB color and profile
                    im = im.convert("RGB")
                    output_icc = icc_raw if keep_icc else None
                else:
                    # Non-RGB space with profile (e.g. CMYK): convert to sRGB
                    im = _apply_icc_to_srgb(im, icc_raw, src_profile)
                    # When converted to another space, never keep the non-RGB ICC
                    output_icc = SRGB_ICC_BYTES if keep_icc else None
            elif im.mode in ("RGB", "RGBA", "P"):
                im = im.convert("RGB")
                # Do not assign fake sRGB if no ICC profile was present on RGB
                output_icc = None
            elif im.mode.startswith("I;16"):
                arr = np.asarray(im, dtype=np.float32)
                arr = np.clip(arr / 257.0, 0, 255).round().astype(np.uint8)
                im = Image.fromarray(np.repeat(arr[:, :, None], 3, axis=2))
                output_icc = SRGB_ICC_BYTES if keep_icc else None
            elif im.mode in ("I", "F"):
                arr = np.clip(np.asarray(im, dtype=np.float32), 0, 255).astype(np.uint8)
                im = Image.fromarray(np.repeat(arr[:, :, None], 3, axis=2))
                output_icc = SRGB_ICC_BYTES if keep_icc else None
            else:
                # CMYK or other non-RGB without ICC
                im = im.convert("RGB")
                output_icc = SRGB_ICC_BYTES if keep_icc else None

        if alpha is not None:
            im.putalpha(alpha)

        arr_out = np.ascontiguousarray(np.asarray(im))
        return arr_out, alpha is not None, output_icc
