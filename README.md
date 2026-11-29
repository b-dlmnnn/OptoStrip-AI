# OptoStrip-AI

**Real-Time Colorimetric Assay Reader & Automated Batch QC System for Portable Point-of-Care (POC) Devices**

[![Live Demo](https://shields.io)](https://streamlit.app)
[![PyPI Package](https://shields.io)](https://pypi.org)
[![Python](https://shields.io)](https://python.org)
[![OpenCV](https://shields.io)](https://opencv.org)

**OptoStrip-AI** is a lightweight computer vision pipeline designed to eliminate ambient illumination bias and camera perspective drift in smartphone-based colorimetric diagnostics (such as portable LAMP/PCR assay readers and microfluidic test strips).

Core calibration algorithms are also extracted and published as an open-source Python package: **`pip install optocalib-lab`**.

---

## Key Engineering Features

* **ArUco Perspective & Scale Lock (<5 ms):** Automatically detects 4 corner fiducial markers (`DICT_4X4_50`, IDs 0-3) inside portable reader enclosures and rectifies skewed smartphone photos to a standardized orthogonal grid, with an automatic contour-based grid fallback when markers are absent.
* **Perceptual White-Balance Calibration (Delta-E76):** Normalizes channel gains against an integrated white reference patch, quantifying illumination correction in perceptual CIELAB color space.
* **CIELAB b* Colorimetric Quantification:** Evaluates yellow-to-pink/red reaction shifts using the perceptual b* chrominance axis, outperforming raw RGB thresholding under uneven LED or ambient lighting.
* **Automated Batch Quality Control (QC):** Enforces Positive Control (`T1: PC`) and No-Template Control (`T2: NTC`) validation gates before classifying field samples (`T3-T8`), preventing false positives from reagent contamination or amplification failure.
* **Real-Time Edge Latency:** Runs end-to-end perspective rectification, calibration, segmentation, and QC reporting in ~10-14 ms per image on CPU.

---

## Hardware Integration (Portable Detection Enclosures)

Designed for seamless integration with 3D-printed / laser-cut portable optical readers:
1. Place a compact calibration mat containing 4 corner ArUco markers and a white reference strip inside the reaction chamber.
2. Mount any smartphone onto the top optical cradle—regardless of minor focal length or angle differences across phone models, **OptoStrip-AI** locks onto the chamber grid with zero ROI drift.

---

## Quick Start

```bash
git clone https://github.com
cd OptoStrip-AI
pip install -r requirements.txt
streamlit run app.py
```

### Standalone Calibration Library
```bash
pip install optocalib-lab
```
```python
import cv2
from optocalib import calibrate_image, measure_roi_lab

result = calibrate_image(cv2.imread("strip_photo.jpg"))
print("ArUco Locked:", result["aruco_locked"], "| Delta-E76:", result["delta_e_after"])
```
