"""GPU backend: nvImageCodec (nvJPEG) decode/encode + CuPy resampling.

The whole hot path stays in device memory:

    file bytes --(nvjpeg decode)--> VRAM uint8 --(CUDA resample)--> VRAM uint8
              --(nvjpeg encode)--> compressed bytes (host, ~10-50 KB)

Only the compressed bitstream ever crosses PCIe after the initial upload.
"""

from __future__ import annotations

import contextlib
import math
import os
import sys
import threading
import warnings
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

warnings.filterwarnings("ignore", message=r".*CUDA path could not be detected.*", category=UserWarning)


@contextlib.contextmanager
def _silence_c_stderr():
    try:
        sys.stderr.flush()
        stderr_fd = 2
        saved_fd = os.dup(stderr_fd)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, stderr_fd)
        os.close(devnull)
        try:
            yield
        finally:
            os.dup2(saved_fd, stderr_fd)
            os.close(saved_fd)
    except Exception:
        yield

from .geometry import Plan
from .presets import auto_subsampling

_CUDA_SRC = r"""
extern "C" __global__
void rs_h(const unsigned char* __restrict__ src,
          float* __restrict__ dst,
          const int* __restrict__ idx,
          const float* __restrict__ w,
          int src_w, int src_h, int dst_w, int taps)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= src_h) return;
    const unsigned char* row = src + (long long)y * src_w * 3;
    float r = 0.f, g = 0.f, b = 0.f;
    const int* ip = idx + x * taps;
    const float* wp = w + x * taps;
    for (int k = 0; k < taps; ++k) {
        const unsigned char* p = row + (long long)ip[k] * 3;
        const float ww = wp[k];
        r += p[0] * ww; g += p[1] * ww; b += p[2] * ww;
    }
    float* o = dst + ((long long)y * dst_w + x) * 3;
    o[0] = r; o[1] = g; o[2] = b;
}

extern "C" __global__
void rs_v(const float* __restrict__ src,
          unsigned char* __restrict__ dst,
          const int* __restrict__ idx,
          const float* __restrict__ w,
          int src_h, int dst_w, int dst_h, int taps)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;
    float r = 0.f, g = 0.f, b = 0.f;
    const int* ip = idx + y * taps;
    const float* wp = w + y * taps;
    for (int k = 0; k < taps; ++k) {
        const float* p = src + ((long long)ip[k] * dst_w + x) * 3;
        const float ww = wp[k];
        r += p[0] * ww; g += p[1] * ww; b += p[2] * ww;
    }
    unsigned char* o = dst + ((long long)y * dst_w + x) * 3;
    o[0] = (unsigned char)fminf(fmaxf(r + 0.5f, 0.f), 255.f);
    o[1] = (unsigned char)fminf(fmaxf(g + 0.5f, 0.f), 255.f);
    o[2] = (unsigned char)fminf(fmaxf(b + 0.5f, 0.f), 255.f);
}

extern "C" __global__
void box_reduce(const unsigned char* __restrict__ src,
                unsigned char* __restrict__ dst,
                int src_w, int src_h, int dst_w, int dst_h, int k)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;
    const int x0 = x * k, y0 = y * k;
    const int x1 = min(x0 + k, src_w), y1 = min(y0 + k, src_h);
    int r = 0, g = 0, b = 0, n = 0;
    for (int yy = y0; yy < y1; ++yy) {
        const unsigned char* row = src + (long long)yy * src_w * 3;
        for (int xx = x0; xx < x1; ++xx) {
            const unsigned char* p = row + (long long)xx * 3;
            r += p[0]; g += p[1]; b += p[2]; ++n;
        }
    }
    const float inv = 1.0f / (float)n;
    unsigned char* o = dst + ((long long)y * dst_w + x) * 3;
    o[0] = (unsigned char)(r * inv + 0.5f);
    o[1] = (unsigned char)(g * inv + 0.5f);
    o[2] = (unsigned char)(b * inv + 0.5f);
}

extern "C" __global__
void alpha_over(const unsigned char* __restrict__ src,
                unsigned char* __restrict__ dst,
                long long npix,
                float br, float bg, float bb)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npix) return;
    const float a = src[i * 4 + 3] * (1.0f / 255.0f);
    const float ia = 1.0f - a;
    const unsigned char* p = src + i * 4;
    unsigned char* o = dst + i * 3;
    o[0] = (unsigned char)fminf(fmaxf(p[0] * a + br * ia + 0.5f, 0.f), 255.f);
    o[1] = (unsigned char)fminf(fmaxf(p[1] * a + bg * ia + 0.5f, 0.f), 255.f);
    o[2] = (unsigned char)fminf(fmaxf(p[2] * a + bb * ia + 0.5f, 0.f), 255.f);
}

__device__ inline float fast_hash_float(unsigned int x, unsigned int y, unsigned int c, unsigned int seed) {
    unsigned int h = x * 374761393u + y * 668265263u + c * 3266489917u + seed;
    h = (h ^ (h >> 13)) * 1274126177u;
    return (float)(h & 0x00FFFFFF) * (1.0f / 16777216.0f);
}

__device__ inline float tpdf_dither(int x, int y, int c) {
    float u1 = fast_hash_float((unsigned int)x, (unsigned int)y, (unsigned int)c, 0x9e3779b9u);
    float u2 = fast_hash_float((unsigned int)x, (unsigned int)y, (unsigned int)c, 0x85ebca6bu);
    return u1 + u2 - 1.0f;
}

__device__ inline unsigned char linear_to_srgb_dither_u8(float x, int px, int py, int c, int dither_enabled) {
    x = fminf(fmaxf(x, 0.0f), 1.0f);
    float s = (x <= 0.0031308f) ? (x * 12.92f) : (1.055f * powf(x, 1.0f / 2.4f) - 0.055f);
    float val = s * 255.0f;
    if (dither_enabled) {
        val += tpdf_dither(px, py, c);
    }
    return (unsigned char)fminf(fmaxf(roundf(val), 0.0f), 255.0f);
}

__device__ inline unsigned char linear_to_srgb_u8(float x) {
    return linear_to_srgb_dither_u8(x, 0, 0, 0, 0);
}

extern "C" __global__
void rs_h_lin(const unsigned char* __restrict__ src,
              float* __restrict__ dst,
              const int* __restrict__ idx,
              const float* __restrict__ w,
              const float* __restrict__ lut,
              int src_w, int src_h, int dst_w, int taps)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= src_h) return;
    const unsigned char* row = src + (long long)y * src_w * 3;
    float r = 0.f, g = 0.f, b = 0.f;
    const int* ip = idx + x * taps;
    const float* wp = w + x * taps;
    for (int k = 0; k < taps; ++k) {
        const unsigned char* p = row + (long long)ip[k] * 3;
        const float ww = wp[k];
        r += lut[p[0]] * ww;
        g += lut[p[1]] * ww;
        b += lut[p[2]] * ww;
    }
    float* o = dst + ((long long)y * dst_w + x) * 3;
    o[0] = r; o[1] = g; o[2] = b;
}

extern "C" __global__
void rs_v_lin(const float* __restrict__ src,
              unsigned char* __restrict__ dst,
              const int* __restrict__ idx,
              const float* __restrict__ w,
              int src_h, int dst_w, int dst_h, int taps,
              int dither_enabled)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;
    float r = 0.f, g = 0.f, b = 0.f;
    const int* ip = idx + y * taps;
    const float* wp = w + y * taps;
    for (int k = 0; k < taps; ++k) {
        const float* p = src + ((long long)ip[k] * dst_w + x) * 3;
        const float ww = wp[k];
        r += p[0] * ww;
        g += p[1] * ww;
        b += p[2] * ww;
    }
    unsigned char* o = dst + ((long long)y * dst_w + x) * 3;
    o[0] = linear_to_srgb_dither_u8(r, x, y, 0, dither_enabled);
    o[1] = linear_to_srgb_dither_u8(g, x, y, 1, dither_enabled);
    o[2] = linear_to_srgb_dither_u8(b, x, y, 2, dither_enabled);
}

extern "C" __global__
void box_reduce_lin(const unsigned char* __restrict__ src,
                    unsigned char* __restrict__ dst,
                    const float* __restrict__ lut,
                    int src_w, int src_h, int dst_w, int dst_h, int k)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;
    const int x0 = x * k, y0 = y * k;
    const int x1 = min(x0 + k, src_w), y1 = min(y0 + k, src_h);
    float r = 0.f, g = 0.f, b = 0.f;
    int n = 0;
    for (int yy = y0; yy < y1; ++yy) {
        const unsigned char* row = src + (long long)yy * src_w * 3;
        for (int xx = x0; xx < x1; ++xx) {
            const unsigned char* p = row + (long long)xx * 3;
            r += lut[p[0]]; g += lut[p[1]]; b += lut[p[2]]; ++n;
        }
    }
    const float inv = 1.0f / (float)n;
    unsigned char* o = dst + ((long long)y * dst_w + x) * 3;
    o[0] = linear_to_srgb_u8(r * inv);
    o[1] = linear_to_srgb_u8(g * inv);
    o[2] = linear_to_srgb_u8(b * inv);
}

extern "C" __global__
void alpha_over_lin(const unsigned char* __restrict__ src,
                    unsigned char* __restrict__ dst,
                    const float* __restrict__ lut,
                    long long npix,
                    float br_lin, float bg_lin, float bb_lin)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npix) return;
    const float a = src[i * 4 + 3] * (1.0f / 255.0f);
    const float ia = 1.0f - a;
    const unsigned char* p = src + i * 4;
    unsigned char* o = dst + i * 3;
    float r = lut[p[0]] * a + br_lin * ia;
    float g = lut[p[1]] * a + bg_lin * ia;
    float b = lut[p[2]] * a + bb_lin * ia;
    o[0] = linear_to_srgb_u8(r);
    o[1] = linear_to_srgb_u8(g);
    o[2] = linear_to_srgb_u8(b);
}

extern "C" __global__
void p3_to_srgb_u8(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    const float* __restrict__ srgb_lut,
    int total_pixels,
    int channels
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pixels) return;

    int i = idx * channels;
    float r_lin = srgb_lut[src[i]];
    float g_lin = srgb_lut[src[i + 1]];
    float b_lin = srgb_lut[src[i + 2]];

    float r_out = 1.2249f * r_lin - 0.2249f * g_lin;
    float g_out = -0.0420f * r_lin + 1.0420f * g_lin;
    float b_out = -0.0197f * r_lin - 0.0786f * g_lin + 1.0983f * b_lin;

    dst[i]     = linear_to_srgb_u8(r_out);
    dst[i + 1] = linear_to_srgb_u8(g_out);
    dst[i + 2] = linear_to_srgb_u8(b_out);
    if (channels == 4) {
        dst[i + 3] = src[i + 3];
    }
}

extern "C" __global__
void p3_to_srgb_lin(
    float* __restrict__ arr,
    int total_pixels,
    int channels
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pixels) return;

    int i = idx * channels;
    float r = arr[i];
    float g = arr[i + 1];
    float b = arr[i + 2];

    arr[i]     = 1.2249f * r - 0.2249f * g;
    arr[i + 1] = -0.0420f * r + 1.0420f * g;
    arr[i + 2] = -0.0197f * r - 0.0786f * g + 1.0983f * b;
}

__device__ inline int reflect101(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * n - 2 - i;
    }
    return i;
}

extern "C" __global__
void dither_linear_to_srgb(
    const float* __restrict__ src,
    unsigned char* __restrict__ dst,
    int w, int h, int channels, int dither_enabled
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int idx = (y * w + x) * channels;
    dst[idx]     = linear_to_srgb_dither_u8(src[idx], x, y, 0, dither_enabled);
    dst[idx + 1] = linear_to_srgb_dither_u8(src[idx + 1], x, y, 1, dither_enabled);
    dst[idx + 2] = linear_to_srgb_dither_u8(src[idx + 2], x, y, 2, dither_enabled);
    if (channels == 4) {
        dst[idx + 3] = (unsigned char)fminf(fmaxf(roundf(src[idx + 3] * 255.0f), 0.0f), 255.0f);
    }
}

extern "C" __global__
void chroma_denoise_h(
    const unsigned char* __restrict__ src,
    float* __restrict__ cb_cr_blur_h,
    const float* __restrict__ weights,
    int half, int w, int h, int channels
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float sum_cb = 0.0f;
    float sum_cr = 0.0f;

    for (int k = -half; k <= half; ++k) {
        int sx = reflect101(x + k, w);
        int idx = (y * w + sx) * channels;
        float r = (float)src[idx];
        float g = (float)src[idx + 1];
        float b = (float)src[idx + 2];

        float cb = -0.168736f * r - 0.331264f * g + 0.5f * b;
        float cr =  0.5f * r - 0.418688f * g - 0.081312f * b;

        float wt = weights[k + half];
        sum_cb += cb * wt;
        sum_cr += cr * wt;
    }

    int out_idx = (y * w + x) * 2;
    cb_cr_blur_h[out_idx]     = sum_cb;
    cb_cr_blur_h[out_idx + 1] = sum_cr;
}

extern "C" __global__
void chroma_denoise_v(
    const unsigned char* __restrict__ src,
    const float* __restrict__ cb_cr_blur_h,
    unsigned char* __restrict__ dst,
    const float* __restrict__ weights,
    int half, int w, int h, int channels
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float sum_cb = 0.0f;
    float sum_cr = 0.0f;

    for (int k = -half; k <= half; ++k) {
        int sy = reflect101(y + k, h);
        int idx = (sy * w + x) * 2;
        float wt = weights[k + half];
        sum_cb += cb_cr_blur_h[idx] * wt;
        sum_cr += cb_cr_blur_h[idx + 1] * wt;
    }

    int in_idx = (y * w + x) * channels;
    float r_orig = (float)src[in_idx];
    float g_orig = (float)src[in_idx + 1];
    float b_orig = (float)src[in_idx + 2];

    float y_val = 0.299f * r_orig + 0.587f * g_orig + 0.114f * b_orig;

    float r_new = y_val + 1.402f * sum_cr;
    float g_new = y_val - 0.344136f * sum_cb - 0.714136f * sum_cr;
    float b_new = y_val + 1.772f * sum_cb;

    float y_rec = 0.299f * r_new + 0.587f * g_new + 0.114f * b_new;
    float dy = y_val - y_rec;
    r_new += dy + 0.5f;
    g_new += dy + 0.5f;
    b_new += dy + 0.5f;

    dst[in_idx]     = (unsigned char)min(max((int)r_new, 0), 255);
    dst[in_idx + 1] = (unsigned char)min(max((int)g_new, 0), 255);
    dst[in_idx + 2] = (unsigned char)min(max((int)b_new, 0), 255);
    if (channels == 4) {
        dst[in_idx + 3] = src[in_idx + 3];
    }
}

extern "C" __global__
void vibrance_u8(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    long long npix,
    int channels,
    float vibrance
) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npix) return;

    int idx = i * channels;
    float r = (float)src[idx];
    float g = (float)src[idx + 1];
    float b = (float)src[idx + 2];

    float max_c = fmaxf(r, fmaxf(g, b));
    float min_c = fminf(r, fminf(g, b));
    float sat = (max_c - min_c) / (max_c + 0.001f);

    float y  =  0.299f * r + 0.587f * g + 0.114f * b;
    float cb = -0.168736f * r - 0.331264f * g + 0.5f * b + 128.0f;
    float cr =  0.5f * r - 0.418688f * g - 0.081312f * b + 128.0f;

    float d_cb = (cb - 108.0f) * (1.0f / 18.0f);
    float d_cr = (cr - 152.0f) * (1.0f / 16.0f);
    float d_sq = d_cb * d_cb + d_cr * d_cr;
    float skin_weight = (d_sq < 4.0f) ? __expf(-d_sq) : 0.0f;

    float boost = vibrance * (1.0f - sat) * (1.0f - 0.85f * skin_weight);

    float r_out = y + (r - y) * (1.0f + boost) + 0.5f;
    float g_out = y + (g - y) * (1.0f + boost) + 0.5f;
    float b_out = y + (b - y) * (1.0f + boost) + 0.5f;

    dst[idx]     = (unsigned char)min(max((int)r_out, 0), 255);
    dst[idx + 1] = (unsigned char)min(max((int)g_out, 0), 255);
    dst[idx + 2] = (unsigned char)min(max((int)b_out, 0), 255);
    if (channels == 4) {
        dst[idx + 3] = src[idx + 3];
    }
}

extern "C" __global__
void clarity_downsample_4x(
    const unsigned char* __restrict__ src,
    float* __restrict__ dst,
    int src_w, int src_h, int dst_w, int dst_h, int channels
) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= dst_w || dy >= dst_h) return;

    int sx0 = dx * 4;
    int sy0 = dy * 4;
    float sum_y = 0.0f;
    int count = 0;

    for (int y = sy0; y < min(sy0 + 4, src_h); ++y) {
        for (int x = sx0; x < min(sx0 + 4, src_w); ++x) {
            int idx = (y * src_w + x) * channels;
            sum_y += 0.299f * (float)src[idx] + 0.587f * (float)src[idx + 1] + 0.114f * (float)src[idx + 2];
            count++;
        }
    }
    dst[dy * dst_w + dx] = sum_y / (float)max(count, 1);
}

extern "C" __global__
void clarity_blur_h(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ weights,
    int half, int w, int h
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float sum = 0.0f;
    for (int k = -half; k <= half; ++k) {
        int sx = reflect101(x + k, w);
        sum += src[y * w + sx] * weights[k + half];
    }
    dst[y * w + x] = sum;
}

extern "C" __global__
void clarity_blur_v(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ weights,
    int half, int w, int h
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float sum = 0.0f;
    for (int k = -half; k <= half; ++k) {
        int sy = reflect101(y + k, h);
        sum += src[sy * w + x] * weights[k + half];
    }
    dst[y * w + x] = sum;
}

extern "C" __global__
void clarity_apply(
    const unsigned char* __restrict__ src,
    const float* __restrict__ lowpass,
    unsigned char* __restrict__ dst,
    int src_w, int src_h, int low_w, int low_h, int channels,
    float amount
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= src_w || y >= src_h) return;

    float u = (x + 0.5f) * ((float)low_w / (float)src_w) - 0.5f;
    float v = (y + 0.5f) * ((float)low_h / (float)src_h) - 0.5f;

    int x0 = (int)floorf(u);
    int y0 = (int)floorf(v);
    int x1 = min(x0 + 1, low_w - 1);
    int y1 = min(y0 + 1, low_h - 1);
    x0 = max(x0, 0);
    y0 = max(y0, 0);

    float fx = u - floorf(u);
    float fy = v - floorf(v);

    float p00 = lowpass[y0 * low_w + x0];
    float p10 = lowpass[y0 * low_w + x1];
    float p01 = lowpass[y1 * low_w + x0];
    float p11 = lowpass[y1 * low_w + x1];

    float y_blur = (1.0f - fy) * ((1.0f - fx) * p00 + fx * p10) + fy * ((1.0f - fx) * p01 + fx * p11);

    int idx = (y * src_w + x) * channels;
    float r = (float)src[idx];
    float g = (float)src[idx + 1];
    float b = (float)src[idx + 2];
    float y_orig = 0.299f * r + 0.587f * g + 0.114f * b;

    float diff = y_orig - y_blur;
    float diff_comp = diff / (1.0f + fabsf(diff) * (1.0f / 35.0f));

    float mask = 1.0f;
    if (y_orig < 25.0f) mask = y_orig * (1.0f / 25.0f);
    else if (y_orig > 230.0f) mask = (255.0f - y_orig) * (1.0f / 25.0f);

    float delta = amount * diff_comp * mask;

    dst[idx]     = (unsigned char)min(max((int)(r + delta + 0.5f), 0), 255);
    dst[idx + 1] = (unsigned char)min(max((int)(g + delta + 0.5f), 0), 255);
    dst[idx + 2] = (unsigned char)min(max((int)(b + delta + 0.5f), 0), 255);
    if (channels == 4) {
        dst[idx + 3] = src[idx + 3];
    }
}

extern "C" __global__
void hist_luma_64(
    const unsigned char* __restrict__ src,
    unsigned int* __restrict__ hist,
    int total_pixels,
    int channels
) {
    __shared__ unsigned int s_hist[64];
    int tid = threadIdx.x;
    if (tid < 64) s_hist[tid] = 0;
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_pixels) {
        int i = idx * channels;
        int y = (int)(0.299f * (float)src[i] + 0.587f * (float)src[i + 1] + 0.114f * (float)src[i + 2]);
        int bin = min(max(y >> 2, 0), 63);
        atomicAdd(&s_hist[bin], 1);
    }
    __syncthreads();

    if (tid < 64) {
        atomicAdd(&hist[tid], s_hist[tid]);
    }
}

extern "C" __global__
void make_auto_level_lut(
    const unsigned int* __restrict__ hist,
    unsigned char* __restrict__ lut,
    int total_pixels,
    float clip_lo,
    float clip_hi
) {
    int tid = threadIdx.x;
    if (tid >= 256) return;

    __shared__ int s_min;
    __shared__ int s_max;

    if (tid == 0) {
        int target_lo = (int)(total_pixels * clip_lo);
        int target_hi = (int)(total_pixels * (1.0f - clip_hi));
        int sum = 0;
        int b_min = 0;
        int b_max = 255;
        bool found_lo = false;

        for (int b = 0; b < 64; ++b) {
            sum += hist[b];
            if (!found_lo && sum >= target_lo) {
                b_min = b * 4;
                found_lo = true;
            }
            if (sum >= target_hi) {
                b_max = min(b * 4 + 3, 255);
                break;
            }
        }
        s_min = b_min;
        s_max = b_max;
    }
    __syncthreads();

    int b_min = s_min;
    int b_max = s_max;
    int span = b_max - b_min;
    if (span < 1) span = 1;

    if (span >= 240) {
        lut[tid] = (unsigned char)tid;
    } else {
        float val = ((float)tid - (float)b_min) * (255.0f / (float)span) + 0.5f;
        lut[tid] = (unsigned char)min(max((int)val, 0), 255);
    }
}

extern "C" __global__
void remap_lut(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    const unsigned char* __restrict__ lut,
    long long total_pixels,
    int channels
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pixels) return;

    long long i = idx * channels;
    dst[i]     = lut[src[i]];
    dst[i + 1] = lut[src[i + 1]];
    dst[i + 2] = lut[src[i + 2]];
    if (channels == 4) {
        dst[i + 3] = src[i + 3];
    }
}
"""


class GpuUnavailable(RuntimeError):
    """Raised when the GPU stack cannot be used at all."""


@dataclass
class GpuInfo:
    device_name: str
    compute_capability: str
    total_vram_gb: float
    driver_version: str
    nvimgcodec_version: str
    cuda_runtime: str
    free_vram_gb: float


def _kernel_value(dist: np.ndarray, name: str) -> np.ndarray:
    if name == "box":
        return (np.abs(dist) <= 0.5).astype(np.float32)
    if name == "bilinear":
        d = np.abs(dist)
        return np.clip(1.0 - d, 0.0, None).astype(np.float32)
    # lanczos3
    d = np.abs(dist)
    out = np.zeros_like(d, dtype=np.float32)
    small = d < 3.0
    x = d[small]
    out[small] = np.sinc(x) * np.sinc(x / 3.0)
    return out


def build_weights(src_len: int, dst_len: int, scale: float, offset: float,
                  filt: str) -> tuple[np.ndarray, np.ndarray]:
    """Precompute a separable resampling table (indices + normalised weights).

    ``scale`` is dst/src, ``offset`` is the source-space origin of the region
    being resampled (used by the ``cover`` crop).
    """
    from .resampling import build_separable_weights
    return build_separable_weights(src_len, dst_len, scale, offset, filt)


class GpuEngine:
    """Batched decode -> resize -> encode on one CUDA context."""

    name = "gpu"

    def __init__(self, filter_name: str = "lanczos3", strict: bool = False,
                 max_table_cache: int = 256, optimize_huffman: bool = False):
        if strict:
            raise GpuUnavailable("strict GPU-only codec attestation is unsupported; "
                                 "nvImageCodec automatic routing can use CPU plugins")
        try:
            import cupy as cp
            import nvidia.nvimgcodec as nvimg
        except Exception as exc:  # pragma: no cover - environment dependent
            raise GpuUnavailable(f"CUDA python stack not importable: {exc}") from exc

        self.cp = cp
        self.nvimg = nvimg
        self.filter = filter_name
        self.strict = strict
        self.backend_policy = "nvImageCodec automatic (actual plugin unverified)"
        self.optimize_huffman = optimize_huffman

        try:
            cp.cuda.Device(0).use()
            props = cp.cuda.runtime.getDeviceProperties(0)
        except Exception as exc:
            raise GpuUnavailable(f"no usable CUDA device: {exc}") from exc

        with _silence_c_stderr():
            self._decoder = nvimg.Decoder()
            self._encoder = nvimg.Encoder()
        # nvImageCodec applies the EXIF orientation itself (verified against
        # PIL for all 8 cases), so no extra device copy is needed here.
        self._decode_rgb = nvimg.DecodeParams()
        self._decode_rgb.color_spec = nvimg.SRGB
        self._decode_rgb.sample_format = nvimg.I_RGB
        self._decode_rgb.apply_exif_orientation = True
        self._decode_rgba = nvimg.DecodeParams()
        self._decode_rgba.color_spec = nvimg.SRGB
        self._decode_rgba.sample_format = nvimg.I_RGBA
        self._decode_rgba.apply_exif_orientation = True

        self._rs_h = cp.RawKernel(_CUDA_SRC, "rs_h")
        self._rs_v = cp.RawKernel(_CUDA_SRC, "rs_v")
        self._alpha = cp.RawKernel(_CUDA_SRC, "alpha_over")
        self._box = cp.RawKernel(_CUDA_SRC, "box_reduce")
        self._rs_h_lin = cp.RawKernel(_CUDA_SRC, "rs_h_lin")
        self._rs_v_lin = cp.RawKernel(_CUDA_SRC, "rs_v_lin")
        self._alpha_lin = cp.RawKernel(_CUDA_SRC, "alpha_over_lin")
        self._box_lin = cp.RawKernel(_CUDA_SRC, "box_reduce_lin")
        self._p3_to_srgb_u8 = cp.RawKernel(_CUDA_SRC, "p3_to_srgb_u8")
        self._p3_to_srgb_lin = cp.RawKernel(_CUDA_SRC, "p3_to_srgb_lin")
        self._dither_lin = cp.RawKernel(_CUDA_SRC, "dither_linear_to_srgb")
        self._chroma_h = cp.RawKernel(_CUDA_SRC, "chroma_denoise_h")
        self._chroma_v = cp.RawKernel(_CUDA_SRC, "chroma_denoise_v")
        self._vibrance = cp.RawKernel(_CUDA_SRC, "vibrance_u8")
        self._clarity_ds = cp.RawKernel(_CUDA_SRC, "clarity_downsample_4x")
        self._clarity_bh = cp.RawKernel(_CUDA_SRC, "clarity_blur_h")
        self._clarity_bv = cp.RawKernel(_CUDA_SRC, "clarity_blur_v")
        self._clarity_app = cp.RawKernel(_CUDA_SRC, "clarity_apply")
        self._hist_luma = cp.RawKernel(_CUDA_SRC, "hist_luma_64")
        self._make_lut = cp.RawKernel(_CUDA_SRC, "make_auto_level_lut")
        self._remap_lut = cp.RawKernel(_CUDA_SRC, "remap_lut")
        self._weights_cache: dict[float, tuple] = {}
        from .color_management import SRGB_TO_LINEAR_LUT
        self._srgb_lut_gpu = cp.asarray(SRGB_TO_LINEAR_LUT)
        self._block = (32, 8)
        self._table_cache: dict[tuple, tuple] = {}
        self._cache_lock = threading.Lock()
        self._max_cache = max_table_cache
        self._cache_bytes = 0
        self._cache_limit = 64 * 2**20

        free, total = cp.cuda.runtime.memGetInfo()
        drv = cp.cuda.runtime.driverGetVersion()
        nv = getattr(nvimg, "__version__", "?")
        rt = cp.cuda.runtime.runtimeGetVersion()
        self.info = GpuInfo(
            device_name=props["name"].decode() if isinstance(props["name"], bytes)
            else str(props["name"]),
            compute_capability=f"{props['major']}.{props['minor']}",
            total_vram_gb=total / 2 ** 30,
            free_vram_gb=free / 2 ** 30,
            driver_version=f"{drv // 1000}.{(drv % 1000) // 10}",
            nvimgcodec_version=str(nv),
            cuda_runtime=f"{rt // 1000}.{(rt % 1000) // 10}",
        )

    def activate(self):
        """Select the engine device in the worker, not just in its creator."""
        self.cp.cuda.Device(0).use()
        self.cp.cuda.Stream.null.use()

    def synchronize(self):
        self.cp.cuda.Stream.null.synchronize()

    def clear_cache(self):
        with self._cache_lock:
            self._table_cache.clear()
            self._cache_bytes = 0

    # -- capabilities --------------------------------------------------------
    def self_test(self) -> tuple[bool, str]:
        """End-to-end smoke test of the accelerated path."""
        import io

        from PIL import Image

        rng = np.random.default_rng(7)
        arr = (rng.random((480, 640, 3)) * 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, "JPEG", quality=92)
        try:
            plan = Plan(640, 480, 320, 240, 0.0, 0.0, 640.0, 480.0)
            with _silence_c_stderr():
                out = self.process_bytes(buf.getvalue(), plan, 90, 2)
            w, h = self._jpeg_size(out)
            if (w, h) != (320, 240):
                return False, f"unexpected output size {w}x{h}"
            return True, "decode+resize+encode OK"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    @staticmethod
    def _jpeg_size(jpeg: bytes) -> tuple[int, int]:
        from .imageio_meta import jpeg_dimensions

        return jpeg_dimensions(jpeg)

    # -- tables --------------------------------------------------------------
    def _table(self, src_len: int, dst_len: int, scale: float, offset: float):
        key = (src_len, dst_len, round(scale, 6), round(offset, 3), self.filter)
        with self._cache_lock:
            hit = self._table_cache.get(key)
        if hit is not None:
            return hit
        idx, w = build_weights(src_len, dst_len, scale, offset, self.filter)
        dev = (self.cp.asarray(idx), self.cp.asarray(w))
        with self._cache_lock:
            size = int(idx.nbytes + w.nbytes)
            while self._table_cache and (len(self._table_cache) >= self._max_cache or
                                        self._cache_bytes + size > self._cache_limit):
                old = self._table_cache.pop(next(iter(self._table_cache)))
                self._cache_bytes -= sum(int(x.nbytes) for x in old)
            if size <= self._cache_limit:
                self._table_cache[key] = dev
                self._cache_bytes += size
        return dev

    # -- device helpers ------------------------------------------------------
    def to_device(self, rgb: np.ndarray):
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] not in (3, 4):
            raise ValueError("upload requires packed uint8 RGB/RGBA")
        return self.cp.asarray(np.ascontiguousarray(rgb))

    def apply_orientation(self, arr, orientation: int):
        cp = self.cp
        if orientation == 1:
            return arr
        if orientation == 2:
            return cp.ascontiguousarray(arr[:, ::-1])
        if orientation == 3:
            return cp.ascontiguousarray(arr[::-1, ::-1])
        if orientation == 4:
            return cp.ascontiguousarray(arr[::-1])
        if orientation == 5:
            return cp.ascontiguousarray(arr.transpose(1, 0, 2))
        if orientation == 6:
            return cp.ascontiguousarray(cp.rot90(arr, -1))
        if orientation == 7:
            return cp.ascontiguousarray(arr.transpose(1, 0, 2)[::-1, ::-1])
        if orientation == 8:
            return cp.ascontiguousarray(cp.rot90(arr, 1))
        return arr

    def alpha_to_rgb(self, arr, bg: tuple[int, int, int], linear_light: bool = False):
        cp = self.cp
        if arr.dtype != cp.uint8 or arr.ndim != 3 or int(arr.shape[2]) != 4:
            raise ValueError("alpha composite requires uint8 RGBA")
        arr = cp.ascontiguousarray(arr)
        h, w = arr.shape[0], arr.shape[1]
        out = cp.empty((h, w, 3), dtype=cp.uint8)
        n = h * w
        block = 256
        grid = ((n + block - 1) // block,)
        if linear_light:
            from .color_management import SRGB_TO_LINEAR_LUT
            br_lin = float(SRGB_TO_LINEAR_LUT[int(bg[0])])
            bg_lin = float(SRGB_TO_LINEAR_LUT[int(bg[1])])
            bb_lin = float(SRGB_TO_LINEAR_LUT[int(bg[2])])
            self._alpha_lin(grid, (block,),
                            (arr, out, self._srgb_lut_gpu, np.int64(n),
                             np.float32(br_lin), np.float32(bg_lin), np.float32(bb_lin)))
        else:
            self._alpha(grid, (block,),
                        (arr, out, np.int64(n),
                         np.float32(bg[0]), np.float32(bg[1]), np.float32(bg[2])))
        return out

    def convert_display_p3_to_srgb(self, arr):
        """Convert Display P3 packed uint8 array (RGB or RGBA) to sRGB in VRAM."""
        cp = self.cp
        if arr.dtype != cp.uint8 or arr.ndim != 3 or int(arr.shape[2]) not in (3, 4):
            raise ValueError("P3 to sRGB conversion requires packed uint8 RGB/RGBA")
        arr = cp.ascontiguousarray(arr)
        h, w, channels = arr.shape
        n = h * w
        block = 256
        grid = ((n + block - 1) // block,)
        out = cp.empty_like(arr)
        self._p3_to_srgb_u8(grid, (block,),
                            (arr, out, self._srgb_lut_gpu, np.int32(n), np.int32(channels)))
        return out

    def _get_weights(self, radius: float):
        key = round(float(radius), 3)
        if key in self._weights_cache:
            return self._weights_cache[key]
        import math, cv2
        ksize = int(math.ceil(radius * 3.0)) * 2 + 1
        weights = cv2.getGaussianKernel(ksize, radius, cv2.CV_32F).flatten()
        w_gpu = self.cp.asarray(weights, dtype=self.cp.float32)
        half = ksize // 2
        res = (w_gpu, half)
        if len(self._weights_cache) < 128:
            self._weights_cache[key] = res
        return res

    def apply_chroma_denoise(self, arr, radius: float = 1.8):
        """Denoise chrominance channels without affecting luminance sharpness."""
        if radius <= 0.0:
            return arr
        cp = self.cp
        h, w = arr.shape[:2]
        channels = int(arr.shape[2]) if arr.ndim == 3 else 1
        if channels not in (3, 4):
            return arr
        w_gpu, half = self._get_weights(radius)
        cb_cr_tmp = cp.empty((h, w, 2), dtype=cp.float32)
        out = cp.empty_like(arr)
        threads = (16, 16)
        grid = ((w + 15) // 16, (h + 15) // 16)
        self._chroma_h(grid, threads, (arr, cb_cr_tmp, w_gpu, np.int32(half), np.int32(w), np.int32(h), np.int32(channels)))
        self._chroma_v(grid, threads, (arr, cb_cr_tmp, out, w_gpu, np.int32(half), np.int32(w), np.int32(h), np.int32(channels)))
        return out

    def apply_vibrance(self, arr, amount: float = 0.20):
        """Boost muted colors with skin tone protection."""
        if abs(amount) < 0.001:
            return arr
        cp = self.cp
        h, w = arr.shape[:2]
        channels = int(arr.shape[2]) if arr.ndim == 3 else 1
        if channels not in (3, 4):
            return arr
        npix = h * w
        block = 256
        grid = ((npix + block - 1) // block,)
        out = cp.empty_like(arr)
        self._vibrance(grid, (block,), (arr, out, np.int64(npix), np.int32(channels), np.float32(amount)))
        return out

    def apply_clarity(self, arr, amount: float = 0.28, radius: float = 4.0):
        """Enhance local microcontrast via 4x downscaled lowpass pyramid."""
        if abs(amount) < 0.001:
            return arr
        cp = self.cp
        h, w = arr.shape[:2]
        channels = int(arr.shape[2]) if arr.ndim == 3 else 1
        if channels not in (3, 4):
            return arr
        lw, lh = max(1, (w + 3) // 4), max(1, (h + 3) // 4)
        y_low = cp.empty((lh, lw), dtype=cp.float32)
        y_low_tmp = cp.empty((lh, lw), dtype=cp.float32)
        y_blur = cp.empty((lh, lw), dtype=cp.float32)
        out = cp.empty_like(arr)

        w_gpu, half = self._get_weights(radius)
        threads = (16, 16)
        grid_low = ((lw + 15) // 16, (lh + 15) // 16)
        grid_full = ((w + 15) // 16, (h + 15) // 16)

        self._clarity_ds(grid_low, threads, (arr, y_low, np.int32(w), np.int32(h), np.int32(lw), np.int32(lh), np.int32(channels)))
        self._clarity_bh(grid_low, threads, (y_low, y_low_tmp, w_gpu, np.int32(half), np.int32(lw), np.int32(lh)))
        self._clarity_bv(grid_low, threads, (y_low_tmp, y_blur, w_gpu, np.int32(half), np.int32(lw), np.int32(lh)))
        self._clarity_app(grid_full, threads, (arr, y_blur, out, np.int32(w), np.int32(h), np.int32(lw), np.int32(lh), np.int32(channels), np.float32(amount)))
        return out

    def apply_auto_levels(self, arr, clip_percent: float = 0.001):
        """Expand dynamic range via GPU 64-bin histogram analysis and adaptive LUT."""
        cp = self.cp
        h, w = arr.shape[:2]
        channels = int(arr.shape[2]) if arr.ndim == 3 else 1
        if channels not in (3, 4):
            return arr
        npix = h * w
        block = 256
        grid = ((npix + block - 1) // block,)

        hist_gpu = cp.zeros(64, dtype=cp.uint32)
        lut_gpu = cp.empty(256, dtype=cp.uint8)
        out = cp.empty_like(arr)

        self._hist_luma(grid, (block,), (arr, hist_gpu, np.int32(npix), np.int32(channels)))
        self._make_lut((1,), (256,), (hist_gpu, lut_gpu, np.int32(npix), np.float32(clip_percent), np.float32(clip_percent)))
        self._remap_lut(grid, (block,), (arr, out, lut_gpu, np.int64(npix), np.int32(channels)))
        return out

    def apply_dither(self, float_lin_arr, dither: bool = True):
        """Convert float linear-light RGB array to uint8 sRGB with TPDF dithering."""
        cp = self.cp
        h, w = float_lin_arr.shape[:2]
        channels = int(float_lin_arr.shape[2]) if float_lin_arr.ndim == 3 else 1
        out = cp.empty(float_lin_arr.shape, dtype=cp.uint8)
        threads = (16, 16)
        grid = ((w + 15) // 16, (h + 15) // 16)
        self._dither_lin(grid, threads, (float_lin_arr, out, np.int32(w), np.int32(h), np.int32(channels), np.int32(1 if dither else 0)))
        return out

    def _prefilter_factor(self, plan: Plan) -> int:
        """Integer box-reduction factor applied before the resample.

        Large downscales need dozens of lanczos taps per output pixel; a
        coalesced k x k box pass first cuts the gather cost by ~k^2 and also
        acts as a proper antialiasing prefilter (same idea as ``PIL.reduce``).
        """
        if self.filter == "box":
            return 1
        fx = 1.0 / plan.scale_x if plan.scale_x > 0 else 1.0
        fy = 1.0 / plan.scale_y if plan.scale_y > 0 else 1.0
        f = min(fx, fy)
        if f < 4.0:
            return 1
        return max(1, min(int(f // 2), 8))

    def box_reduce(self, src, k: int, linear_light: bool = False):
        cp = self.cp
        src_h, src_w = int(src.shape[0]), int(src.shape[1])
        dst_w = (src_w + k - 1) // k
        dst_h = (src_h + k - 1) // k
        out = cp.empty((dst_h, dst_w, 3), dtype=cp.uint8)
        bx, by = self._block
        if linear_light:
            self._box_lin(((dst_w + bx - 1) // bx, (dst_h + by - 1) // by), (bx, by),
                          (src, out, self._srgb_lut_gpu, src_w, src_h, dst_w, dst_h, np.int32(k)))
        else:
            self._box(((dst_w + bx - 1) // bx, (dst_h + by - 1) // by), (bx, by),
                      (src, out, src_w, src_h, dst_w, dst_h, np.int32(k)))
        return out

    def resize(self, src, plan: Plan, linear_light: bool = False, dither: bool = False):
        cp = self.cp
        if src.dtype != cp.uint8 or src.ndim != 3 or int(src.shape[2]) != 3:
            raise ValueError("CUDA resize requires uint8 HWC RGB (C3)")
        src = cp.ascontiguousarray(src)
        if tuple(src.shape[:2]) != (plan.src_h, plan.src_w):
            raise ValueError("decoded size differs from oriented geometry")
        if plan.is_identity:
            return cp.ascontiguousarray(src)

        k = self._prefilter_factor(plan)
        if k > 1:
            src = self.box_reduce(src, k, linear_light=linear_light)
            inv = 1.0 / k
            plan = Plan(
                src_w=max(1, int(round(plan.src_w * inv))),
                src_h=max(1, int(round(plan.src_h * inv))),
                out_w=plan.out_w, out_h=plan.out_h,
                x0=plan.x0 * inv, y0=plan.y0 * inv,
                cw=plan.cw * inv, ch=plan.ch * inv,
            )

        src_h, src_w = int(src.shape[0]), int(src.shape[1])
        ix, wx = self._table(src_w, plan.out_w, plan.scale_x, plan.x0)
        iy, wy = self._table(src_h, plan.out_h, plan.scale_y, plan.y0)
        taps_x = int(wx.shape[1])
        taps_y = int(wy.shape[1])

        tmp = cp.empty((src_h, plan.out_w, 3), dtype=cp.float32)
        bx, by = self._block
        if linear_light:
            self._rs_h_lin(((plan.out_w + bx - 1) // bx, (src_h + by - 1) // by),
                           (bx, by), (src, tmp, ix, wx, self._srgb_lut_gpu, src_w, src_h, plan.out_w, taps_x))
            out = cp.empty((plan.out_h, plan.out_w, 3), dtype=cp.uint8)
            self._rs_v_lin(((plan.out_w + bx - 1) // bx, (plan.out_h + by - 1) // by),
                           (bx, by), (tmp, out, iy, wy, src_h, plan.out_w, plan.out_h, taps_y, np.int32(1 if dither else 0)))
        else:
            self._rs_h(((plan.out_w + bx - 1) // bx, (src_h + by - 1) // by),
                       (bx, by), (src, tmp, ix, wx, src_w, src_h, plan.out_w, taps_x))
            out = cp.empty((plan.out_h, plan.out_w, 3), dtype=cp.uint8)
            self._rs_v(((plan.out_w + bx - 1) // bx, (plan.out_h + by - 1) // by),
                       (bx, by), (tmp, out, iy, wy, src_h, plan.out_w, plan.out_h, taps_y))
        return out

    def _encode_params(self, quality: int, subsampling: int, format: str = "jpeg"):
        nvimg = self.nvimg
        ep = nvimg.EncodeParams()
        fmt = format.lower()
        if fmt == "png":
            return ep
        ep.quality_type = nvimg.QUALITY
        ep.quality_value = int(quality)
        if fmt == "jpeg":
            ep.chroma_subsampling = {
                0: nvimg.CSS_444, 1: nvimg.CSS_422, 2: nvimg.CSS_420
            }[subsampling]
            if self.optimize_huffman:
                jp = ep.jpeg_params
                jp.optimized_huffman = True
        return ep

    def encode(self, arr, quality: int, subsampling: int,
               qtables: tuple[list[int], list[int]] | None = None,
               format: str = "jpeg") -> bytes:
        """Encode a frame (default JPEG, also supports WebP/PNG).

        ``qtables`` (the quantisation tables of the source file) is accepted
        for interface symmetry with the CPU engine, but nvJPEG cannot write
        custom quantisation tables - the quality number is used instead.
        """
        if arr.dtype != self.cp.uint8 or arr.ndim != 3 or int(arr.shape[2]) != 3:
            raise ValueError(f"{format.upper()} encoder requires uint8 RGB")
        arr = self.cp.ascontiguousarray(arr)
        fmt = format.lower()
        cs = self._encoder.encode(arr, fmt,
                                  params=self._encode_params(quality, subsampling, format=fmt))
        if cs is None:
            raise RuntimeError(f"nvImageCodec {fmt} encode failed")
        return bytes(cs)

    # -- public API ----------------------------------------------------------
    def _recycle_decoder_if_needed(self) -> None:
        """Best-effort memory-pressure mitigation, not proof of a library leak.

        Opaque codec allocations and other processes are outside our budget.
        Rebuilding can stall and is not a hard VRAM bound.
        """
        cp = self.cp
        free, total = cp.cuda.runtime.memGetInfo()
        if free < total * 0.30:
            with _silence_c_stderr():
                self._decoder = self.nvimg.Decoder()
            cp.get_default_memory_pool().free_all_blocks()

    def decode_batch(self, datas: Sequence[bytes], want_alpha: Sequence[bool]):
        """Decode a batch in one nvJPEG call per colour layout."""
        nvimg = self.nvimg
        self._recycle_decoder_if_needed()
        streams: list[Optional[object]] = []
        for d in datas:
            try:
                streams.append(nvimg.CodeStream(d))
            except Exception:
                streams.append(None)  # header unreadable -> treated as failure

        rgb_idx = [i for i, a in enumerate(want_alpha)
                   if not a and streams[i] is not None]
        rgba_idx = [i for i, a in enumerate(want_alpha)
                    if a and streams[i] is not None]
        result: list[Optional[object]] = [None] * len(datas)
        for idxs, params in ((rgb_idx, self._decode_rgb),
                             (rgba_idx, self._decode_rgba)):
            if not idxs:
                continue
            # one batched nvJPEG call per colour layout
            with _silence_c_stderr():
                imgs = self._decoder.decode([streams[i] for i in idxs], params=params)
            for j, i in enumerate(idxs):
                img = imgs[j]
                if img is None:
                    continue
                result[i] = self.cp.asarray(img)

        # Do not retry alpha as RGB: callers must use alpha-aware host fallback.
        self.cp.cuda.Stream.null.synchronize()
        return result

    def process_array(self, arr, plan: Plan, quality: int, subsampling: int,
                      bg: tuple[int, int, int] = (255, 255, 255),
                      qtables: tuple[list[int], list[int]] | None = None,
                      linear_light: bool = False) -> bytes:
        if int(arr.shape[2]) == 4:
            arr = self.alpha_to_rgb(arr, bg, linear_light=linear_light)
        small = self.resize(arr, plan, linear_light=linear_light)
        return self.encode(small, quality, subsampling, qtables)

    def process_bytes(self, data: bytes, plan: Plan, quality: int,
                      subsampling: int) -> bytes:
        arr = self.decode_batch([data], [False])[0]
        if arr is None:
            raise RuntimeError("decode failed")
        return self.process_array(arr, plan, quality, subsampling)


def resolve_subsampling(name: str, quality: int) -> int:
    from .presets import SUBSAMPLING_NAMES

    v = SUBSAMPLING_NAMES[name]
    return auto_subsampling(quality) if v is None else v
