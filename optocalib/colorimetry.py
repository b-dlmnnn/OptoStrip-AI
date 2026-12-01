"""CIE colorimetry: sRGB ↔ linear RGB ↔ XYZ ↔ Lab, ΔE₇₆, and CIEDE2000."""

from __future__ import annotations

import numpy as np

# sRGB D65 XYZ matrix (IEC 61966-2-1), columns = R,G,B contributions
_RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)

# CIE D65 white point (ASTM E308-01 / IEC 61966-2-1)
_XN, _YN, _ZN = 0.95047, 1.00000, 1.08883

_DELTA = 6.0 / 29.0
_DELTA_CUBE = _DELTA ** 3
_KAPPA = (29.0 / 3.0) ** 3  # 903.296296...


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Apply sRGB EOTF (decode gamma). Input in [0, 1]."""
    x = np.asarray(srgb, dtype=np.float64)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Apply sRGB OETF (encode gamma). Input in [0, 1]."""
    x = np.clip(np.asarray(linear, dtype=np.float64), 0.0, None)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def bgr_to_linear_rgb(bgr: np.ndarray) -> np.ndarray:
    """
    Convert BGR image to scene-linear RGB in [0, 1].

    Supports uint8, uint16 (full-scale 65535), and float arrays already in [0, 1]
    or display-referred [0, 255]/[0, 65535].
    """
    arr = np.asarray(bgr)
    if arr.dtype == np.uint8:
        srgb = arr.astype(np.float64) / 255.0
    elif arr.dtype == np.uint16:
        srgb = arr.astype(np.float64) / 65535.0
    else:
        x = arr.astype(np.float64)
        peak = float(np.nanmax(x)) if x.size else 1.0
        if peak > 1.0 + 1e-6:
            srgb = x / (65535.0 if peak > 255.0 + 1e-6 else 255.0)
        else:
            srgb = x
    # BGR → RGB
    srgb_rgb = srgb[..., ::-1]
    return srgb_to_linear(srgb_rgb).astype(np.float64)


def linear_rgb_to_xyz(linear_rgb: np.ndarray) -> np.ndarray:
    """Convert scene-linear RGB (D65 sRGB primaries) to CIE XYZ."""
    rgb = np.asarray(linear_rgb, dtype=np.float64)
    return rgb @ _RGB_TO_XYZ.T


def xyz_to_lab(xyz: np.ndarray) -> np.ndarray:
    """Convert CIE XYZ to CIE L*a*b* (D65)."""
    xyz = np.asarray(xyz, dtype=np.float64)
    x = xyz[..., 0] / _XN
    y = xyz[..., 1] / _YN
    z = xyz[..., 2] / _ZN

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > _DELTA_CUBE, np.cbrt(t), (t * _KAPPA + 16.0) / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack((L, a, b), axis=-1)


def bgr_to_lab(bgr: np.ndarray) -> np.ndarray:
    """Convert BGR (uint8/uint16/float) to CIE L*a*b* via linear sRGB → XYZ."""
    return xyz_to_lab(linear_rgb_to_xyz(bgr_to_linear_rgb(bgr)))


def mean_lab(bgr: np.ndarray) -> np.ndarray:
    """Mean CIE L*a*b* over an image or ROI (computed in Lab, not mean-then-Lab)."""
    lab = bgr_to_lab(bgr)
    return lab.reshape(-1, 3).mean(axis=0)


def delta_e76(lab1: np.ndarray, lab2: np.ndarray) -> float:
    """CIE 1976 ΔE (Euclidean distance in L*a*b*)."""
    a = np.asarray(lab1, dtype=np.float64).reshape(3)
    b = np.asarray(lab2, dtype=np.float64).reshape(3)
    return float(np.linalg.norm(a - b))


def delta_e00(lab1: np.ndarray, lab2: np.ndarray, kL: float = 1.0, kC: float = 1.0, kH: float = 1.0) -> float:
    """
    CIEDE2000 color difference (Sharma, Wu, Dalal).

    lab1, lab2: CIE L*a*b* triples.
    """
    L1, a1, b1 = (float(x) for x in np.asarray(lab1, dtype=np.float64).reshape(3))
    L2, a2, b2 = (float(x) for x in np.asarray(lab2, dtype=np.float64).reshape(3))

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)

    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)
    C_bar_p = 0.5 * (C1p + C2p)

    def _hp(ap: float, bp: float) -> float:
        if ap == 0.0 and bp == 0.0:
            return 0.0
        h = np.degrees(np.arctan2(bp, ap))
        return h + 360.0 if h < 0.0 else h

    h1p = _hp(a1p, b1)
    h2p = _hp(a2p, b2)

    dLp = L2 - L1
    dCp = C2p - C1p

    if C1p * C2p == 0.0:
        dhp = 0.0
    else:
        dh = h2p - h1p
        if dh > 180.0:
            dh -= 360.0
        elif dh < -180.0:
            dh += 360.0
        dhp = dh

    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp) / 2.0)

    L_bar_p = 0.5 * (L1 + L2)

    if C1p * C2p == 0.0:
        h_bar_p = h1p + h2p
    else:
        h_sum = h1p + h2p
        if abs(h1p - h2p) > 180.0:
            h_bar_p = (h_sum + 360.0) * 0.5 if h_sum < 360.0 else (h_sum - 360.0) * 0.5
        else:
            h_bar_p = h_sum * 0.5

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )

    d_ro = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p7 = C_bar_p ** 7
    R_C = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + 25.0 ** 7))
    S_L = 1.0 + (0.015 * (L_bar_p - 50.0) ** 2) / np.sqrt(20.0 + (L_bar_p - 50.0) ** 2)
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T
    R_T = -np.sin(np.radians(2.0 * d_ro)) * R_C

    return float(
        np.sqrt(
            (dLp / (kL * S_L)) ** 2
            + (dCp / (kC * S_C)) ** 2
            + (dHp / (kH * S_H)) ** 2
            + R_T * (dCp / (kC * S_C)) * (dHp / (kH * S_H))
        )
    )


# Ideal perfect reflecting diffuser under D65
D65_WHITE_LAB = np.array([100.0, 0.0, 0.0], dtype=np.float64)
