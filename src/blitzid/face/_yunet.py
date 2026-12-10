"""YuNet detection constants and output mapping.

YuNet is the OpenCV Zoo millisecond-level face detector (MIT license).
It runs through OpenCV's CPU DNN backend and returns one row per face:
``x, y, w, h``, five ``(x, y)`` landmarks, and a confidence score.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from blitzid.exceptions import ModelError
from blitzid.face._face import Face

YUNET_MODEL_FILENAME = "face_detection_yunet_2026may.onnx"
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2026may.onnx"
)
YUNET_MODEL_SHA256 = "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0"
YUNET_TOP_K = 5000
YUNET_NUM_LANDMARKS = 5


def create_detector(
    model_path: Path,
    det_size: tuple[int, int],
    confidence_threshold: float,
    nms_threshold: float,
) -> cv2.FaceDetectorYN:
    """Create the OpenCV CPU YuNet detector."""
    try:
        return cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            det_size,
            confidence_threshold,
            nms_threshold,
            YUNET_TOP_K,
        )
    except cv2.error as exc:
        raise ModelError(
            f"Failed to load the YuNet model ({type(exc).__name__})"
        ) from exc


def letterbox_image(
    img: NDArray[np.uint8], det_size: tuple[int, int]
) -> tuple[NDArray[np.uint8], float]:
    """Resize *img* keeping aspect ratio into a top-left placed canvas."""
    h, w = img.shape[:2]
    dw, dh = det_size
    scale = min(dw / w, dh / h)
    nw = min(dw, max(1, round(w * scale)))
    nh = min(dh, max(1, round(h * scale)))

    canvas = np.zeros((dh, dw, 3), dtype=img.dtype)
    canvas[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, scale


def map_yunet_faces(
    faces: NDArray[np.float32] | None,
    scale: float,
    image_size: tuple[int, int],
) -> list[Face]:
    """Map YuNet rows back to :class:`Face` records in image coordinates."""
    if faces is None:
        return []

    w, h = image_size
    mapped: list[Face] = []
    for row in faces:
        face = _map_yunet_row(row, scale, w, h)
        if face is not None:
            mapped.append(face)
    return mapped


def _map_yunet_row(
    row: NDArray[np.float32], scale: float, width: int, height: int
) -> Face | None:
    """Validate and map one YuNet row, or None for a degenerate box."""
    values = np.asarray(row, dtype=np.float32)
    if values.size < 4 or not np.all(np.isfinite(values[:4])):
        raise ModelError("YuNet produced non-finite face output")
    x, y, bw, bh = (float(value) for value in values[:4])
    bx1 = max(0, min(int(x / scale), width - 1))
    by1 = max(0, min(int(y / scale), height - 1))
    bx2 = max(0, min(int((x + bw) / scale), width))
    by2 = max(0, min(int((y + bh) / scale), height))
    if bx2 <= bx1 or by2 <= by1:
        return None
    if values.size < 15 or not np.all(np.isfinite(values[:15])):
        raise ModelError("YuNet produced non-finite face output")
    confidence = float(values[14])
    if not 0.0 <= confidence <= 1.0:
        raise ModelError("YuNet produced an out-of-range confidence")
    landmarks = tuple(
        (
            min(max(float(values[4 + 2 * index]) / scale, 0.0), float(width - 1)),
            min(max(float(values[5 + 2 * index]) / scale, 0.0), float(height - 1)),
        )
        for index in range(YUNET_NUM_LANDMARKS)
    )
    return Face(
        bbox=(bx1, by1, bx2 - bx1, by2 - by1),
        confidence=confidence,
        landmarks=landmarks,
    )
