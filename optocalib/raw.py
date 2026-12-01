"""16-bit / scene-linear RAW helpers for OptoCalib."""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np

PathLike = Union[str, bytes]


def normalize_sensor(
    raw: np.ndarray,
    black_level: float = 0.0,
    white_level: Optional[float] = None,
    clip: bool = True,
) -> np.ndarray:
    """
    Convert integer or float sensor data to scene-linear float32 in [0, 1].

    Parameters
    ----------
    raw :
        Sensor image (H, W) or (H, W, C). uint16 preferred; uint8/float also accepted.
    black_level :
        Pedestal subtracted before scaling.
    white_level :
        Saturation level used as the scale denominator. Defaults to dtype max
        (255 / 65535) or 1.0 for float inputs already in [0, 1].
    clip :
        If True, clamp the result to [0, 1].
    """
    arr = np.asarray(raw)
    if white_level is None:
        if np.issubdtype(arr.dtype, np.integer):
            white_level = float(np.iinfo(arr.dtype).max)
        else:
            peak = float(np.nanmax(arr)) if arr.size else 1.0
            white_level = 1.0 if peak <= 1.0 + 1e-6 else (65535.0 if peak > 255.0 + 1e-6 else 255.0)

    scale = float(white_level) - float(black_level)
    if scale <= 0.0:
        raise ValueError("white_level must be greater than black_level")

    linear = (arr.astype(np.float32) - float(black_level)) / scale
    if clip:
        linear = np.clip(linear, 0.0, 1.0)
    return linear


def apply_linear_gains(
    linear_rgb: np.ndarray,
    gains: np.ndarray,
    clip: bool = True,
) -> np.ndarray:
    """Multiply scene-linear RGB/BGR by per-channel gains (broadcast)."""
    out = np.asarray(linear_rgb, dtype=np.float32) * np.asarray(gains, dtype=np.float32).reshape(
        (1,) * (linear_rgb.ndim - 1) + (-1,)
    )
    if clip:
        out = np.clip(out, 0.0, 1.0)
    return out.astype(np.float32)


def linear_to_uint8(linear_rgb: np.ndarray, *, assume_linear: bool = True) -> np.ndarray:
    """
    Encode scene-linear RGB/BGR to uint8 for display.

    If assume_linear is True, applies sRGB OETF first; otherwise treats input as
    already display-referred in [0, 1].
    """
    from .colorimetry import linear_to_srgb

    x = np.asarray(linear_rgb, dtype=np.float64)
    if assume_linear:
        x = linear_to_srgb(x)
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def linear_to_uint16(linear_rgb: np.ndarray, *, assume_linear: bool = True) -> np.ndarray:
    """Encode scene-linear RGB/BGR to uint16 (full-scale 65535) for display/storage."""
    from .colorimetry import linear_to_srgb

    x = np.asarray(linear_rgb, dtype=np.float64)
    if assume_linear:
        x = linear_to_srgb(x)
    return np.clip(np.rint(x * 65535.0), 0, 65535).astype(np.uint16)


def load_raw(
    source: Union[PathLike, np.ndarray],
    black_level: float = 0.0,
    white_level: Optional[float] = None,
    use_camera_wb: bool = True,
) -> Tuple[np.ndarray, dict]:
    """
    Load a RAW file (via rawpy, optional) or normalize an ndarray to linear RGB.

    Returns
    -------
    linear_rgb : float32 array in [0, 1], shape (H, W, 3) RGB order
    meta : dict with black_level, white_level, bit_depth, source
    """
    if isinstance(source, (str, bytes)):
        try:
            import rawpy  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Reading RAW files requires the optional 'rawpy' package. "
                "Install with: pip install optocalib-lab[raw]  or  pip install rawpy"
            ) from exc

        with rawpy.imread(source) as raw:
            # rawpy postprocess yields gamma-encoded uint8/16 RGB; request linear-ish
            # 16-bit and then undo a mild assumption: use unprocessed linear if possible.
            rgb = raw.postprocess(
                use_camera_wb=use_camera_wb,
                no_auto_bright=True,
                output_bps=16,
                gamma=(1, 1),  # linear output
            )
            bl = float(np.mean(raw.black_level_per_channel)) if white_level is None else black_level
            wl = float(raw.white_level) if white_level is None else float(white_level)
            # postprocess with gamma (1,1) already yields near-linear 16-bit; normalize
            # without re-applying black level (already handled by rawpy).
            linear = normalize_sensor(rgb, black_level=0.0, white_level=65535.0)
            meta = {
                "black_level": bl,
                "white_level": wl,
                "bit_depth": 16,
                "source": "rawpy",
                "color_order": "RGB",
            }
            return linear.astype(np.float32), meta

    arr = np.asarray(source)
    if arr.ndim == 2:
        raise ValueError(
            "Single-channel Bayer arrays must be demosaiced before calibrate_raw; "
            "pass an (H,W,3) array or a RAW file path (requires rawpy)."
        )
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("Expected an (H, W, 3+) color array")

    linear = normalize_sensor(arr[..., :3], black_level=black_level, white_level=white_level)
    # Assume OpenCV-style BGR if caller used cv2; document RGB for rawpy path.
    # For ndarray path we keep channel order as provided and label it.
    bit_depth = 16 if arr.dtype == np.uint16 or (np.issubdtype(arr.dtype, np.floating) and float(np.nanmax(arr) if arr.size else 0) > 255) else (
        8 if arr.dtype == np.uint8 else 32
    )
    meta = {
        "black_level": float(black_level),
        "white_level": float(white_level) if white_level is not None else (
            float(np.iinfo(arr.dtype).max) if np.issubdtype(arr.dtype, np.integer) else 1.0
        ),
        "bit_depth": bit_depth,
        "source": "ndarray",
        "color_order": "as_provided",
    }
    return linear.astype(np.float32), meta
