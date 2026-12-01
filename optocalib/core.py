"""ArUco-locked perspective alignment and colorimetric calibration."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from .accelerate import post_detect_linear, post_detect_uint8
from .colorimetry import (
    D65_WHITE_LAB,
    bgr_to_lab,
    delta_e00,
    delta_e76,
    linear_rgb_to_xyz,
    mean_lab,
    xyz_to_lab,
)
from .raw import linear_to_uint8, load_raw, normalize_sensor

ArrayLike = np.ndarray
Box = Tuple[int, int, int, int]


def _detection_preview(bgr_like: np.ndarray) -> np.ndarray:
    """Build an 8-bit BGR preview for ArUco detection."""
    if bgr_like.dtype == np.uint8:
        return bgr_like
    preview = np.asarray(bgr_like, dtype=np.float64)
    if float(np.nanmax(preview) if preview.size else 0.0) <= 1.0 + 1e-6:
        return linear_to_uint8(preview, assume_linear=True)
    return np.clip(preview, 0, 255).astype(np.uint8)


def detect_homography(
    bgr_like: np.ndarray,
    out_w: int,
    out_h: int,
) -> Tuple[Optional[np.ndarray], bool]:
    """
    Detect ArUco IDs 0–3 and return a src→dst homography (or None if unlocked).

    Detection cost is excluded from the post-detect latency budget.
    """
    h, w = bgr_like.shape[:2]
    detect_src = _detection_preview(bgr_like)

    target_w = 600
    scale = target_w / float(w) if w > target_w else 1.0
    small = (
        cv2.resize(detect_src, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else detect_src
    )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    corners, ids, _ = detector.detectMarkers(gray)

    if ids is None or len(ids) < 4:
        return None, False

    centers = {}
    for i, mid in enumerate(ids.flatten()):
        if int(mid) in (0, 1, 2, 3):
            pts = corners[i].reshape(4, 2) / scale
            centers[int(mid)] = pts.mean(axis=0)
    if not all(k in centers for k in (0, 1, 2, 3)):
        return None, False

    src_pts = np.array((centers[0], centers[1], centers[2], centers[3]), dtype=np.float32)
    dst_pts = np.array(
        ((0, 0), (out_w - 1, 0), (out_w - 1, out_h - 1), (0, out_h - 1)),
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return matrix, True


def _detect_and_warp(
    bgr_like: np.ndarray,
    out_w: int,
    out_h: int,
) -> Tuple[np.ndarray, bool]:
    """Backward-compatible helper: detect + OpenCV warp (used by tests / debugging)."""
    M, locked = detect_homography(bgr_like, out_w, out_h)
    if bgr_like.dtype == np.uint8:
        if M is None:
            aligned = cv2.resize(bgr_like, (out_w, out_h))
        else:
            aligned = cv2.warpPerspective(bgr_like, M, (out_w, out_h), flags=cv2.INTER_LINEAR)
    else:
        src = bgr_like.astype(np.float32)
        if M is None:
            aligned = cv2.resize(src, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        else:
            aligned = cv2.warpPerspective(src, M, (out_w, out_h), flags=cv2.INTER_LINEAR)
    return aligned, locked


def _target_lab_uint8(gray_level: float = 240.0) -> np.ndarray:
    """CIE Lab of the intended neutral display white (BGR gray_level)."""
    patch = np.full((1, 1, 3), gray_level, dtype=np.uint8)
    return bgr_to_lab(patch).reshape(3)


def _lab_metrics(patch_bgr: np.ndarray, target_lab: np.ndarray) -> Tuple[float, float, np.ndarray]:
    lab = mean_lab(patch_bgr)
    return delta_e76(lab, target_lab), delta_e00(lab, target_lab), lab


def calibrate_image(
    bgr_img: np.ndarray,
    out_w: int = 820,
    out_h: int = 360,
    ref_box: Box = (35, 85, 95, 275),
) -> Dict[str, Any]:
    """
    ArUco-lock, white-balance, and report CIE ΔE₇₆ / CIEDE2000 vs target white.

    Accepts uint8 BGR (legacy path). Returns the same keys as v0.1 plus
    ``delta_e00_before``, ``delta_e00_after``, and ``lab_ref_after``.
    Post-detect warp+gain uses Numba when installed, else NumPy/OpenCV.
    """
    if bgr_img.ndim != 3 or bgr_img.shape[2] < 3:
        raise ValueError("bgr_img must be an (H, W, 3) BGR image")

    # Legacy uint8 path: preserve display-referred gain behavior
    if bgr_img.dtype == np.uint8:
        M, locked = detect_homography(bgr_img, out_w, out_h)
        x1, y1, x2, y2 = ref_box
        fused = post_detect_uint8(bgr_img, M, out_w, out_h, ref_box, target_gray=240.0)
        calibrated = fused["image"]
        gains = fused["gains_bgr"]
        ref_before = fused["ref_before"]
        ref_after = calibrated[y1:y2, x1:x2]

        target = _target_lab_uint8(240.0)
        de76_b, de00_b, _ = _lab_metrics(ref_before, target)
        de76_a, de00_a, lab_after = _lab_metrics(ref_after, target)

        return {
            "image": calibrated,
            "aruco_locked": locked,
            "delta_e_before": round(de76_b, 2),
            "delta_e_after": round(de76_a, 2),
            "delta_e00_before": round(de00_b, 2),
            "delta_e00_after": round(de00_a, 2),
            "gains_bgr": [round(float(g), 3) for g in gains],
            "lab_ref_after": {
                "L": round(float(lab_after[0]), 2),
                "a": round(float(lab_after[1]), 2),
                "b": round(float(lab_after[2]), 2),
            },
            "backend": fused["backend"],
        }

    # uint16 / float: treat as sensor or display data via the linear RAW path
    return calibrate_raw(
        bgr_img,
        out_w=out_w,
        out_h=out_h,
        ref_box=ref_box,
        color_order="BGR",
    )


def calibrate_raw(
    source: Union[str, bytes, np.ndarray],
    out_w: int = 820,
    out_h: int = 360,
    ref_box: Box = (35, 85, 95, 275),
    black_level: float = 0.0,
    white_level: Optional[float] = None,
    target_linear: float = 1.0,
    color_order: str = "BGR",
) -> Dict[str, Any]:
    """
    16-bit / scene-linear calibration path.

    Parameters
    ----------
    source :
        RAW file path (requires rawpy) or (H, W, 3) ndarray (uint16/float/uint8).
    color_order :
        Channel order of ndarray input: ``\"BGR\"`` (OpenCV) or ``\"RGB\"``.
        Ignored for rawpy file loads (always RGB).
    target_linear :
        Per-channel linear level the white reference is scaled toward (default 1.0).

    Returns keys compatible with ``calibrate_image``, plus linear buffers and meta.
    """
    if isinstance(source, np.ndarray):
        arr = np.asarray(source)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError("source array must be (H, W, 3+)")
        linear = normalize_sensor(arr[..., :3], black_level=black_level, white_level=white_level)
        meta = {
            "black_level": float(black_level),
            "white_level": float(white_level)
            if white_level is not None
            else (
                float(np.iinfo(arr.dtype).max)
                if np.issubdtype(arr.dtype, np.integer)
                else 1.0
            ),
            "bit_depth": 16 if arr.dtype == np.uint16 else (8 if arr.dtype == np.uint8 else 32),
            "source": "ndarray",
            "color_order": color_order.upper(),
        }
        if color_order.upper() == "BGR":
            linear_bgr = linear.astype(np.float32)
            linear_rgb = linear_bgr[..., ::-1].copy()
        elif color_order.upper() == "RGB":
            linear_rgb = linear.astype(np.float32)
            linear_bgr = linear_rgb[..., ::-1].copy()
        else:
            raise ValueError("color_order must be 'BGR' or 'RGB'")
    else:
        linear_rgb, meta = load_raw(source, black_level=black_level, white_level=white_level)
        linear_bgr = linear_rgb[..., ::-1].copy()
        meta["color_order"] = "RGB"

    M, locked = detect_homography(linear_bgr, out_w, out_h)
    x1, y1, x2, y2 = ref_box
    fused = post_detect_linear(
        linear_bgr, M, out_w, out_h, ref_box, target_linear=float(target_linear)
    )
    calibrated_bgr = fused["image_linear"]
    gains_bgr = fused["gains_bgr"]
    gains_rgb = gains_bgr[::-1].copy()
    calibrated_rgb = calibrated_bgr[..., ::-1]
    ref_before_bgr = fused["ref_before"]
    ref_before_rgb = ref_before_bgr[..., ::-1]
    ref_after_rgb = calibrated_rgb[y1:y2, x1:x2]

    def _mean_lab_linear_rgb(rgb: np.ndarray) -> np.ndarray:
        return xyz_to_lab(linear_rgb_to_xyz(rgb)).reshape(-1, 3).mean(axis=0)

    target_rgb = np.array([target_linear, target_linear, target_linear], dtype=np.float64)
    target_lab = xyz_to_lab(linear_rgb_to_xyz(target_rgb)).reshape(3)
    if float(target_linear) >= 1.0 - 1e-9:
        target_lab = D65_WHITE_LAB.copy()

    lab_before = _mean_lab_linear_rgb(ref_before_rgb)
    lab_after = _mean_lab_linear_rgb(ref_after_rgb)
    de76_b = delta_e76(lab_before, target_lab)
    de76_a = delta_e76(lab_after, target_lab)
    de00_b = delta_e00(lab_before, target_lab)
    de00_a = delta_e00(lab_after, target_lab)

    image_u8 = linear_to_uint8(calibrated_bgr, assume_linear=True)

    return {
        "image": image_u8,
        "image_linear": calibrated_bgr.astype(np.float32),
        "image_linear_rgb": calibrated_rgb.astype(np.float32).copy(),
        "aruco_locked": locked,
        "delta_e_before": round(de76_b, 2),
        "delta_e_after": round(de76_a, 2),
        "delta_e00_before": round(de00_b, 2),
        "delta_e00_after": round(de00_a, 2),
        "gains_bgr": [round(float(g), 3) for g in gains_bgr],
        "gains_rgb": [round(float(g), 3) for g in gains_rgb],
        "lab_ref_after": {
            "L": round(float(lab_after[0]), 2),
            "a": round(float(lab_after[1]), 2),
            "b": round(float(lab_after[2]), 2),
        },
        "bit_depth": meta.get("bit_depth", 16),
        "black_level": meta.get("black_level", black_level),
        "white_level": meta.get("white_level", white_level),
        "meta": meta,
        "backend": fused["backend"],
    }


def measure_roi_lab(calibrated_bgr: np.ndarray, box: Sequence[int]) -> Dict[str, float]:
    """
    Measure mean CIE L*a*b* in a ROI.

    Uses proper sRGB → linear → XYZ → Lab (D65). Accepts uint8 BGR or
    scene-linear float BGR in [0, 1].
    """
    x1, y1, x2, y2 = box
    roi = calibrated_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        raise ValueError("ROI is empty")

    if np.issubdtype(roi.dtype, np.floating) and float(np.nanmax(roi)) <= 1.0 + 1e-6:
        # Scene-linear BGR
        lab = xyz_to_lab(linear_rgb_to_xyz(roi[..., ::-1])).reshape(-1, 3).mean(axis=0)
    else:
        lab = mean_lab(roi)

    return {
        "L": round(float(lab[0]), 2),
        "a": round(float(lab[1]), 2),
        "b": round(float(lab[2]), 2),
    }
