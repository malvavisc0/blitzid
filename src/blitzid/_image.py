"""Image loading and validation for face detection.

Handles loading from file paths, numpy arrays, and PIL Images.
Normalizes all inputs to 3-channel BGR ``np.ndarray``.

Encoded images (paths and upload bytes) are dimension-checked from their
headers before a decoder allocates pixel buffers. A compressed image can
be far smaller than its decoded raster, so the byte-size cap is not a
memory bound on its own.
"""

from __future__ import annotations

import io
import logging
import math
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, TypeGuard, Union

import cv2
import numpy as np

from blitzid.exceptions import BlitzIDError, ImageError

if TYPE_CHECKING:
    from PIL.Image import Image as PILImageType

ImageInput = Union[Path, str, np.ndarray, "PILImageType"]

MIN_DIMENSION = 10
MAX_DIMENSION = 10000
#: Decoded pixel budget. 10000x10000 is still inside MAX_DIMENSION but
#: costs ~300 MB as BGR; this cap keeps a single decode near 120 MB.
MAX_IMAGE_PIXELS = 40_000_000


def _is_pil_image(value: object) -> TypeGuard[PILImageType]:
    """Return whether *value* is a PIL Image."""
    try:
        from PIL.Image import Image as PILImage
    except ImportError:  # pragma: no cover
        return False
    return isinstance(value, PILImage)


def validate_dimensions(width: int, height: int) -> None:
    """Reject dimensions outside the per-side and total-pixel bounds.

    Raises:
        ImageError: If *width*/*height* are outside the accepted bounds.
    """
    if width < MIN_DIMENSION or height < MIN_DIMENSION:
        raise ImageError(
            f"Image too small: {width}x{height}. Minimum size is "
            f"{MIN_DIMENSION}x{MIN_DIMENSION}"
        )
    if width > MAX_DIMENSION or height > MAX_DIMENSION:
        raise ImageError(
            f"Image too large: {width}x{height}. Maximum size is "
            f"{MAX_DIMENSION}x{MAX_DIMENSION}"
        )
    pixels = width * height
    if pixels > MAX_IMAGE_PIXELS:
        raise ImageError(
            f"Image is {width}x{height} ({pixels / 1e6:.1f} MP); the limit is "
            f"{MAX_IMAGE_PIXELS / 1e6:.0f} MP"
        )


def _pillow_image_size(source: object) -> tuple[int, int]:
    """Read an encoded image's header size without decoding pixels.

    Raises:
        BlitzIDError: If Pillow is missing (broken install; it is a
            core dependency).
        ImageError: If *source* is not a recognized image.
    """
    try:
        from PIL import Image as PILImage
        from PIL import UnidentifiedImageError
    except ImportError as e:  # pragma: no cover
        raise BlitzIDError(
            "pillow is a required dependency but is not installed; reinstall blitzid"
        ) from e

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PILImage.DecompressionBombWarning)
            # Pillow is untyped and accepts paths and file-like objects;
            # the header-only open must not decode pixels.
            with PILImage.open(source) as image:  # type: ignore[arg-type]
                width, height = image.size
    except PILImage.DecompressionBombError as e:
        raise ImageError("Could not read image: too large to decode safely") from e
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as e:
        raise ImageError("Could not read image: not a recognized image file") from e
    return int(width), int(height)


def preflight_encoded_image(data: bytes) -> None:
    """Validate encoded image bytes from their header, before decoding.

    Raises:
        ImageError: If the bytes are not a recognized image or exceed the
            dimension/pixel bounds.
    """
    validate_dimensions(*_pillow_image_size(io.BytesIO(data)))


def _preflight_encoded_path(path: Path) -> None:
    """Validate an encoded image path from its header, before decoding."""
    validate_dimensions(*_pillow_image_size(path))


def load_image(
    image_input: ImageInput,
    logger: logging.Logger,
) -> np.ndarray:
    """Load and validate image from any source.

    Encoded inputs are size-checked from their headers before decoding,
    so a compressed decompression bomb is rejected before its raster is
    allocated. Float arrays are accepted in either [0, 1] or [0, 255]
    range and normalized to uint8.

    Args:
        image_input: Path, numpy array, or PIL Image.
        logger: Logger instance for debug messages.

    Returns:
        Image as numpy array in BGR format.

    Raises:
        ImageError: If image cannot be loaded or is invalid.
    """
    try:
        if isinstance(image_input, np.ndarray):
            img = _load_from_array(image_input, logger)
        elif _is_pil_image(image_input):
            img = _load_from_pil(image_input)
        elif isinstance(image_input, (Path, str)):
            img = _load_from_path(Path(image_input))
        else:
            raise ImageError(f"Unsupported image_input type: {type(image_input)}")

        _validate_image(img)
        img = _normalize_channels(img)
        return img

    except (OSError, ValueError, TypeError, cv2.error) as e:
        raise ImageError(f"Unexpected error loading image ({type(e).__name__})") from e


def _load_from_path(path: Path) -> np.ndarray:
    """Load image from file path, preflighting its header first."""
    if not path.exists():
        raise ImageError("Image file was not found")
    if not path.is_file():
        raise ImageError("Image path is not a file")
    if path.stat().st_size == 0:
        raise ImageError("Image file is empty")

    _preflight_encoded_path(path)
    img = cv2.imread(str(path))
    if img is None:
        raise ImageError(
            "Could not read image; the file may be corrupted or in an "
            "unsupported format"
        )
    return img


def _to_uint8(array: np.ndarray, logger: logging.Logger) -> np.ndarray:
    """Normalize a float array to uint8 with a documented range."""
    if not np.all(np.isfinite(array)):
        raise ImageError("Image array contains non-finite values")
    work = array.astype(np.float32, copy=False)
    if work.size:
        low = float(work.min())
        high = float(work.max())
        if low >= 0.0 and high <= 1.0:
            logger.debug("Scaling float image array from [0, 1] to [0, 255]")
            work = work * 255.0
        else:
            logger.debug("Treating float image array as [0, 255]")
    return np.clip(np.rint(work), 0.0, 255.0).astype(np.uint8)


def _load_from_array(array: np.ndarray, logger: logging.Logger) -> np.ndarray:
    """Validate and normalize a numpy image array."""
    if array.size == 0:
        raise ImageError("Image is empty (size = 0)")
    if array.ndim not in (2, 3):
        raise ImageError(f"Image must have 2 or 3 dimensions, got shape {array.shape}")

    if array.dtype == np.uint8:
        normalized = array
    elif array.dtype in (np.float32, np.float64):
        normalized = _to_uint8(array, logger)
    else:
        raise ImageError(
            f"Unsupported image dtype: {array.dtype}. "
            "Expected uint8 or float32/float64."
        )

    return np.ascontiguousarray(normalized)


def _load_from_pil(pil_image: PILImageType) -> np.ndarray:
    """Convert PIL Image to numpy array (BGR), honoring its color mode."""
    validate_dimensions(*pil_image.size)
    if pil_image.mode == "1":
        pil_image = pil_image.convert("L")
    elif pil_image.mode not in {"L", "RGB", "RGBA"}:
        pil_image = pil_image.convert("RGB")
    img_array = np.array(pil_image)
    if img_array.size == 0:
        raise ImageError("PIL Image is empty")

    if img_array.ndim == 2:
        return cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)
    if img_array.shape[2] == 3:
        return cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    return cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)


def _validate_image(img: np.ndarray) -> None:
    """Validate image dimensions and properties."""
    if img.size == 0:
        raise ImageError("Image is empty (size = 0)")
    if len(img.shape) < 2:
        raise ImageError(
            f"Image must have at least 2 dimensions, got shape {img.shape}"
        )

    h, w = int(img.shape[0]), int(img.shape[1])
    validate_dimensions(w, h)


def _normalize_channels(img: np.ndarray) -> np.ndarray:
    """Convert to 3-channel BGR."""
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif len(img.shape) == 3:
        channels = img.shape[2]
        if channels == 1:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif channels == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        elif channels != 3:
            raise ImageError(
                f"Unsupported number of channels: {channels}. "
                "Expected 1, 3, or 4 channels."
            )
    else:
        raise ImageError(f"Unsupported image shape: {img.shape}")
    return img


def crop_with_padding(
    img: np.ndarray,
    bbox: tuple[int, int, int, int],
    padding: float,
) -> np.ndarray:
    """Crop an ``(x, y, w, h)`` box with relative padding, clipped to the image.

    Args:
        img: BGR image array.
        bbox: The box as ``(x, y, w, h)`` in image pixels.
        padding: Relative padding on each side (fraction of w/h).

    Returns:
        The cropped image region.

    Raises:
        ImageError: If the box has a non-positive size, the padding is
            negative or non-finite, or clipping leaves no pixels.
    """
    height, width = img.shape[:2]
    x, y, box_w, box_h = (int(value) for value in bbox)
    if box_w <= 0 or box_h <= 0:
        raise ImageError("Crop box width and height must be positive")
    if not math.isfinite(padding) or padding < 0.0:
        raise ImageError("Crop padding must be finite and non-negative")

    pad_w, pad_h = int(box_w * padding), int(box_h * padding)
    x1, y1 = max(0, x - pad_w), max(0, y - pad_h)
    x2 = min(width, x + box_w + pad_w)
    y2 = min(height, y + box_h + pad_h)
    if x2 <= x1 or y2 <= y1:
        raise ImageError("Crop box lies outside the image")
    return img[y1:y2, x1:x2]
