"""
Fused post-detect warp + white-balance kernels.

Uses Numba JIT when available; otherwise a pure NumPy/OpenCV fallback.
The timed "post-detect" stage assumes ArUco / homography is already solved.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]

try:
    from numba import njit, prange

    HAS_NUMBA = True
except ImportError:  # pragma: no cover - exercised via fallback tests
    HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore[misc]
        def wrap(fn):
            return fn

        if args and callable(args[0]) and not kwargs:
            return args[0]
        return wrap

    def prange(*args):  # type: ignore[misc]
        return range(*args)


def numba_available() -> bool:
    return HAS_NUMBA


# ---------------------------------------------------------------------------
# Numba kernels (also valid as plain Python if Numba is absent)
# ---------------------------------------------------------------------------


@njit(cache=True, fastmath=True)
def _sample_bilinear_u8(src: np.ndarray, u: float, v: float) -> Tuple[float, float, float]:
    sh, sw = src.shape[0], src.shape[1]
    if u < 0.0 or v < 0.0 or u > (sw - 1) or v > (sh - 1):
        return 0.0, 0.0, 0.0
    x0 = int(u)
    y0 = int(v)
    x1 = x0 + 1 if x0 + 1 < sw else x0
    y1 = y0 + 1 if y0 + 1 < sh else y0
    dx = u - x0
    dy = v - y0
    w00 = (1.0 - dx) * (1.0 - dy)
    w10 = dx * (1.0 - dy)
    w01 = (1.0 - dx) * dy
    w11 = dx * dy
    b = w00 * src[y0, x0, 0] + w10 * src[y0, x1, 0] + w01 * src[y1, x0, 0] + w11 * src[y1, x1, 0]
    g = w00 * src[y0, x0, 1] + w10 * src[y0, x1, 1] + w01 * src[y1, x0, 1] + w11 * src[y1, x1, 1]
    r = w00 * src[y0, x0, 2] + w10 * src[y0, x1, 2] + w01 * src[y1, x0, 2] + w11 * src[y1, x1, 2]
    return b, g, r


@njit(cache=True, fastmath=True)
def _sample_bilinear_f32(src: np.ndarray, u: float, v: float) -> Tuple[float, float, float]:
    sh, sw = src.shape[0], src.shape[1]
    if u < 0.0 or v < 0.0 or u > (sw - 1) or v > (sh - 1):
        return 0.0, 0.0, 0.0
    x0 = int(u)
    y0 = int(v)
    x1 = x0 + 1 if x0 + 1 < sw else x0
    y1 = y0 + 1 if y0 + 1 < sh else y0
    dx = u - x0
    dy = v - y0
    w00 = (1.0 - dx) * (1.0 - dy)
    w10 = dx * (1.0 - dy)
    w01 = (1.0 - dx) * dy
    w11 = dx * dy
    b = w00 * src[y0, x0, 0] + w10 * src[y0, x1, 0] + w01 * src[y1, x0, 0] + w11 * src[y1, x1, 0]
    g = w00 * src[y0, x0, 1] + w10 * src[y0, x1, 1] + w01 * src[y1, x0, 1] + w11 * src[y1, x1, 1]
    r = w00 * src[y0, x0, 2] + w10 * src[y0, x1, 2] + w01 * src[y1, x0, 2] + w11 * src[y1, x1, 2]
    return b, g, r


@njit(cache=True, fastmath=True)
def _map_dst_to_src(M_inv: np.ndarray, x: float, y: float) -> Tuple[float, float]:
    denom = M_inv[2, 0] * x + M_inv[2, 1] * y + M_inv[2, 2]
    if abs(denom) < 1e-12:
        return -1.0, -1.0
    u = (M_inv[0, 0] * x + M_inv[0, 1] * y + M_inv[0, 2]) / denom
    v = (M_inv[1, 0] * x + M_inv[1, 1] * y + M_inv[1, 2]) / denom
    return u, v


@njit(cache=True, fastmath=True)
def _roi_mean_and_patch_u8(
    src: np.ndarray,
    M_inv: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    roi_out: np.ndarray,
) -> np.ndarray:
    sb = 0.0
    sg = 0.0
    sr = 0.0
    n = 0
    for y in range(y1, y2):
        for x in range(x1, x2):
            u, v = _map_dst_to_src(M_inv, float(x), float(y))
            b, g, r = _sample_bilinear_u8(src, u, v)
            yy = y - y1
            xx = x - x1
            roi_out[yy, xx, 0] = np.uint8(min(max(b + 0.5, 0.0), 255.0))
            roi_out[yy, xx, 1] = np.uint8(min(max(g + 0.5, 0.0), 255.0))
            roi_out[yy, xx, 2] = np.uint8(min(max(r + 0.5, 0.0), 255.0))
            sb += b
            sg += g
            sr += r
            n += 1
    out = np.empty(3, dtype=np.float64)
    if n == 0:
        out[0] = 1.0
        out[1] = 1.0
        out[2] = 1.0
    else:
        inv = 1.0 / n
        out[0] = sb * inv
        out[1] = sg * inv
        out[2] = sr * inv
    return out


@njit(cache=True, fastmath=True, parallel=True)
def _warp_gain_u8(
    src: np.ndarray,
    M_inv: np.ndarray,
    gains: np.ndarray,
    out: np.ndarray,
) -> None:
    h, w = out.shape[0], out.shape[1]
    gb, gg, gr = gains[0], gains[1], gains[2]
    for y in prange(h):
        for x in range(w):
            u, v = _map_dst_to_src(M_inv, float(x), float(y))
            b, g, r = _sample_bilinear_u8(src, u, v)
            b = b * gb
            g = g * gg
            r = r * gr
            if b < 0.0:
                b = 0.0
            elif b > 255.0:
                b = 255.0
            if g < 0.0:
                g = 0.0
            elif g > 255.0:
                g = 255.0
            if r < 0.0:
                r = 0.0
            elif r > 255.0:
                r = 255.0
            out[y, x, 0] = np.uint8(b + 0.5)
            out[y, x, 1] = np.uint8(g + 0.5)
            out[y, x, 2] = np.uint8(r + 0.5)


@njit(cache=True, fastmath=True)
def _roi_mean_and_patch_f32(
    src: np.ndarray,
    M_inv: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    roi_out: np.ndarray,
) -> np.ndarray:
    sb = 0.0
    sg = 0.0
    sr = 0.0
    n = 0
    for y in range(y1, y2):
        for x in range(x1, x2):
            u, v = _map_dst_to_src(M_inv, float(x), float(y))
            b, g, r = _sample_bilinear_f32(src, u, v)
            yy = y - y1
            xx = x - x1
            roi_out[yy, xx, 0] = b
            roi_out[yy, xx, 1] = g
            roi_out[yy, xx, 2] = r
            sb += b
            sg += g
            sr += r
            n += 1
    out = np.empty(3, dtype=np.float64)
    if n == 0:
        out[0] = 1e-6
        out[1] = 1e-6
        out[2] = 1e-6
    else:
        inv = 1.0 / n
        out[0] = sb * inv
        out[1] = sg * inv
        out[2] = sr * inv
    return out


@njit(cache=True, fastmath=True, parallel=True)
def _warp_gain_f32(
    src: np.ndarray,
    M_inv: np.ndarray,
    gains: np.ndarray,
    out: np.ndarray,
) -> None:
    h, w = out.shape[0], out.shape[1]
    gb, gg, gr = gains[0], gains[1], gains[2]
    for y in prange(h):
        for x in range(w):
            u, v = _map_dst_to_src(M_inv, float(x), float(y))
            b, g, r = _sample_bilinear_f32(src, u, v)
            b = b * gb
            g = g * gg
            r = r * gr
            if b < 0.0:
                b = 0.0
            elif b > 1.0:
                b = 1.0
            if g < 0.0:
                g = 0.0
            elif g > 1.0:
                g = 1.0
            if r < 0.0:
                r = 0.0
            elif r > 1.0:
                r = 1.0
            out[y, x, 0] = b
            out[y, x, 1] = g
            out[y, x, 2] = r


def _resize_matrix(src_w: int, src_h: int, out_w: int, out_h: int) -> np.ndarray:
    """Forward matrix mapping src → dst for a pure resize (same convention as getPerspectiveTransform)."""
    # dst_x = src_x * (out_w-1)/(src_w-1)
    sx = (out_w - 1) / max(src_w - 1, 1)
    sy = (out_h - 1) / max(src_h - 1, 1)
    M = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return M


def _dst_to_src_matrix(M_src_to_dst: np.ndarray) -> np.ndarray:
    """Invert forward homography so dst pixels can be sampled from src (OpenCV convention)."""
    return np.linalg.inv(np.asarray(M_src_to_dst, dtype=np.float64))


_WARM = False


def warmup(out_w: int = 820, out_h: int = 360) -> None:
    """Force-compile Numba kernels once (no-op for NumPy fallback)."""
    global _WARM
    if _WARM or not HAS_NUMBA:
        _WARM = True
        return
    src_u8 = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    src_f32 = np.zeros((out_h, out_w, 3), dtype=np.float32)
    M = np.eye(3, dtype=np.float64)
    M_inv = _dst_to_src_matrix(M)
    gains = np.ones(3, dtype=np.float64)
    out_u8 = np.empty((out_h, out_w, 3), dtype=np.uint8)
    out_f32 = np.empty((out_h, out_w, 3), dtype=np.float32)
    roi_u8 = np.empty((2, 2, 3), dtype=np.uint8)
    roi_f32 = np.empty((2, 2, 3), dtype=np.float32)
    _roi_mean_and_patch_u8(src_u8, M_inv, 0, 0, 2, 2, roi_u8)
    _warp_gain_u8(src_u8, M_inv, gains, out_u8)
    _roi_mean_and_patch_f32(src_f32, M_inv, 0, 0, 2, 2, roi_f32)
    _warp_gain_f32(src_f32, M_inv, gains, out_f32)
    _WARM = True


def post_detect_uint8(
    src_bgr: np.ndarray,
    M_src_to_dst: Optional[np.ndarray],
    out_w: int,
    out_h: int,
    ref_box: Box,
    target_gray: float = 240.0,
    use_numba: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Fused post-detect path for uint8 BGR: ROI mean → gains → warp+gain.

    Parameters
    ----------
    M_src_to_dst :
        Homography from ``getPerspectiveTransform(src, dst)``. If None, uses resize mapping.
    use_numba :
        Force Numba (True) or NumPy (False). Default: use Numba when installed.
    """
    if use_numba is None:
        use_numba = HAS_NUMBA
    if use_numba and not HAS_NUMBA:
        raise RuntimeError("Numba requested but not installed")

    src = np.ascontiguousarray(src_bgr)
    sh, sw = src.shape[:2]
    if M_src_to_dst is None:
        M = _resize_matrix(sw, sh, out_w, out_h)
    else:
        M = np.asarray(M_src_to_dst, dtype=np.float64)

    x1, y1, x2, y2 = ref_box

    if use_numba:
        warmup(out_w, out_h)
        M_inv = np.ascontiguousarray(_dst_to_src_matrix(M), dtype=np.float64)
        ref_before = np.empty((y2 - y1, x2 - x1, 3), dtype=np.uint8)
        mean_bgr = _roi_mean_and_patch_u8(src, M_inv, x1, y1, x2, y2, ref_before)
        mean_bgr = np.maximum(mean_bgr, 1.0)
        gains = (float(target_gray) / mean_bgr).astype(np.float64)
        out = np.empty((out_h, out_w, 3), dtype=np.uint8)
        _warp_gain_u8(src, M_inv, gains, out)
        backend = "numba"
    else:
        aligned = cv2.warpPerspective(src, M, (out_w, out_h), flags=cv2.INTER_LINEAR)
        ref_before = aligned[y1:y2, x1:x2].copy()
        mean_bgr = np.maximum(ref_before.astype(np.float64).mean(axis=(0, 1)), 1.0)
        gains = (float(target_gray) / mean_bgr).astype(np.float64)
        out = np.clip(aligned.astype(np.float32) * gains.reshape(1, 1, 3), 0, 255).astype(np.uint8)
        backend = "numpy"

    return {
        "image": out,
        "ref_before": ref_before,
        "gains_bgr": gains.astype(np.float64),
        "mean_bgr": mean_bgr.astype(np.float64),
        "backend": backend,
        "M": M,
    }


def post_detect_linear(
    src_bgr_linear: np.ndarray,
    M_src_to_dst: Optional[np.ndarray],
    out_w: int,
    out_h: int,
    ref_box: Box,
    target_linear: float = 1.0,
    use_numba: Optional[bool] = None,
) -> Dict[str, Any]:
    """Fused post-detect path for scene-linear float32 BGR in [0, 1]."""
    if use_numba is None:
        use_numba = HAS_NUMBA
    if use_numba and not HAS_NUMBA:
        raise RuntimeError("Numba requested but not installed")

    src = np.ascontiguousarray(src_bgr_linear, dtype=np.float32)
    sh, sw = src.shape[:2]
    if M_src_to_dst is None:
        M = _resize_matrix(sw, sh, out_w, out_h)
    else:
        M = np.asarray(M_src_to_dst, dtype=np.float64)

    x1, y1, x2, y2 = ref_box

    if use_numba:
        warmup(out_w, out_h)
        M_inv = np.ascontiguousarray(_dst_to_src_matrix(M), dtype=np.float64)
        ref_before = np.empty((y2 - y1, x2 - x1, 3), dtype=np.float32)
        mean_bgr = _roi_mean_and_patch_f32(src, M_inv, x1, y1, x2, y2, ref_before)
        mean_bgr = np.maximum(mean_bgr, 1e-6)
        gains = (float(target_linear) / mean_bgr).astype(np.float64)
        out = np.empty((out_h, out_w, 3), dtype=np.float32)
        _warp_gain_f32(src, M_inv, gains, out)
        backend = "numba"
    else:
        aligned = cv2.warpPerspective(
            src.astype(np.float32), M, (out_w, out_h), flags=cv2.INTER_LINEAR
        )
        ref_before = aligned[y1:y2, x1:x2].copy()
        mean_bgr = np.maximum(ref_before.astype(np.float64).mean(axis=(0, 1)), 1e-6)
        gains = (float(target_linear) / mean_bgr).astype(np.float64)
        out = np.clip(aligned * gains.reshape(1, 1, 3), 0.0, 1.0).astype(np.float32)
        backend = "numpy"

    return {
        "image_linear": out,
        "ref_before": ref_before,
        "gains_bgr": gains.astype(np.float64),
        "mean_bgr": mean_bgr.astype(np.float64),
        "backend": backend,
        "M": M,
    }


def benchmark_post_detect_uint8(
    src_bgr: np.ndarray,
    M_src_to_dst: Optional[np.ndarray],
    out_w: int = 820,
    out_h: int = 360,
    ref_box: Box = (35, 85, 95, 275),
    repeats: int = 50,
    use_numba: Optional[bool] = None,
) -> Dict[str, Any]:
    """Return median/mean post-detect latency in milliseconds."""
    import time

    if use_numba is None:
        use_numba = HAS_NUMBA
    if use_numba:
        warmup(out_w, out_h)
        # Extra warm call
        post_detect_uint8(src_bgr, M_src_to_dst, out_w, out_h, ref_box, use_numba=True)

    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        post_detect_uint8(src_bgr, M_src_to_dst, out_w, out_h, ref_box, use_numba=use_numba)
        times.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times, dtype=np.float64)
    return {
        "median_ms": float(np.median(arr)),
        "mean_ms": float(np.mean(arr)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "repeats": repeats,
        "backend": "numba" if use_numba else "numpy",
        "pixels": out_w * out_h,
    }
