"""Unit tests for blitzid._image — image loading and validation.

All tests are pure-function / fast, no model or GPU required.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from blitzid._image import (
    MAX_DIMENSION,
    MIN_DIMENSION,
    _load_from_array,
    _load_from_path,
    _normalize_channels,
    _validate_image,
    load_image,
)
from blitzid.exceptions import ImageError

logger = logging.getLogger("test_image")


class TestLoadFromArray:
    def test_uint8_array_passes(self) -> None:
        arr = np.zeros((100, 100, 3), dtype=np.uint8)
        result = _load_from_array(arr, logger)
        assert result.dtype == np.uint8
        assert result.shape == (100, 100, 3)

    def test_float32_array_normalizes_to_uint8(self) -> None:
        arr = np.full((100, 100, 3), 128.0, dtype=np.float32)
        result = _load_from_array(arr, logger)
        assert result.dtype == np.uint8
        assert result[0, 0, 0] == 128

    def test_float64_normalizes_to_uint8(self) -> None:
        arr = np.zeros((100, 100, 3), dtype=np.float64)
        result = _load_from_array(arr, logger)
        assert result.dtype == np.uint8

    def test_unit_interval_float_scales_to_uint8(self) -> None:
        arr = np.full((10, 10, 3), 0.5, dtype=np.float32)
        result = _load_from_array(arr, logger)
        assert result.dtype == np.uint8
        assert result[0, 0, 0] == 128

    def test_non_finite_float_raises(self) -> None:
        arr = np.full((10, 10, 3), np.nan, dtype=np.float32)
        with pytest.raises(ImageError, match="non-finite"):
            _load_from_array(arr, logger)

    def test_unsupported_dtype_raises(self) -> None:
        arr = np.zeros((100, 100, 3), dtype=np.int16)
        with pytest.raises(ImageError, match="Unsupported image dtype"):
            _load_from_array(arr, logger)

    def test_empty_array_raises(self) -> None:
        arr = np.array([], dtype=np.uint8)
        with pytest.raises(ImageError, match="empty"):
            _load_from_array(arr, logger)


class TestLoadImage:
    def test_unsupported_type_raises(self) -> None:
        with pytest.raises(ImageError, match="Unsupported"):
            load_image(123, logger)  # type: ignore[arg-type]

    def test_dict_type_raises(self) -> None:
        with pytest.raises(ImageError, match="Unsupported"):
            load_image({"key": "value"}, logger)  # type: ignore[arg-type]

    def test_valid_array_end_to_end(self) -> None:
        arr = np.zeros((100, 100, 3), dtype=np.uint8)
        result = load_image(arr, logger)
        assert result.shape == (100, 100, 3)
        assert result.dtype == np.uint8

    def test_string_path(self, tmp_path: Path) -> None:
        import cv2

        img_path = str(tmp_path / "test.png")
        cv2.imwrite(img_path, np.zeros((100, 100, 3), dtype=np.uint8))
        result = load_image(img_path, logger)
        assert result.shape == (100, 100, 3)


class TestValidateImage:
    def test_too_small_raises(self) -> None:
        arr = np.zeros((MIN_DIMENSION - 1, MIN_DIMENSION, 3), dtype=np.uint8)
        with pytest.raises(ImageError, match="too small"):
            _validate_image(arr)

    def test_too_large_raises(self) -> None:
        arr = np.zeros((MAX_DIMENSION + 1, MIN_DIMENSION, 3), dtype=np.uint8)
        with pytest.raises(ImageError, match="too large"):
            _validate_image(arr)

    def test_one_dimensional_raises(self) -> None:
        arr = np.zeros((100,), dtype=np.uint8)
        with pytest.raises(ImageError, match="at least 2 dimensions"):
            _validate_image(arr)

    def test_exact_minimum_passes(self) -> None:
        arr = np.zeros((MIN_DIMENSION, MIN_DIMENSION, 3), dtype=np.uint8)
        _validate_image(arr)

    def test_empty_2d_raises(self) -> None:
        arr = np.zeros((0, 100), dtype=np.uint8)
        with pytest.raises(ImageError, match="empty"):
            _validate_image(arr)


class TestNormalizeChannels:
    def test_grayscale_2d_to_bgr(self) -> None:
        gray = np.zeros((100, 100), dtype=np.uint8)
        result = _normalize_channels(gray)
        assert len(result.shape) == 3
        assert result.shape[2] == 3

    def test_single_channel_to_bgr(self) -> None:
        single = np.zeros((100, 100, 1), dtype=np.uint8)
        result = _normalize_channels(single)
        assert len(result.shape) == 3
        assert result.shape[2] == 3

    def test_bgra_to_bgr(self) -> None:
        rgba = np.zeros((100, 100, 4), dtype=np.uint8)
        result = _normalize_channels(rgba)
        assert len(result.shape) == 3
        assert result.shape[2] == 3

    def test_unsupported_channels_raises(self) -> None:
        five_channel = np.zeros((100, 100, 5), dtype=np.uint8)
        with pytest.raises(ImageError, match="Unsupported number of channels"):
            _normalize_channels(five_channel)

    def test_three_channels_unchanged(self) -> None:
        bgr = np.zeros((100, 100, 3), dtype=np.uint8)
        bgr[10, 10] = [1, 2, 3]
        result = _normalize_channels(bgr)
        assert result.shape[2] == 3
        np.testing.assert_array_equal(result[10, 10], [1, 2, 3])

    def test_bgra_preserves_channel_order(self) -> None:
        bgra = np.zeros((100, 100, 4), dtype=np.uint8)
        bgra[10, 10] = [1, 2, 3, 255]
        result = _normalize_channels(bgra)
        np.testing.assert_array_equal(result[10, 10], [1, 2, 3])

    def test_extra_dimensions_raise(self) -> None:
        with pytest.raises(ImageError, match="Unsupported image shape"):
            _normalize_channels(np.zeros((100, 100, 3, 1), dtype=np.uint8))


class TestLoadFromPath:
    def test_not_found_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ImageError, match="not found"):
            _load_from_path(tmp_path / "nonexistent.png")

    def test_empty_file_raises(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty.png"
        empty.write_bytes(b"")
        with pytest.raises(ImageError, match="empty"):
            _load_from_path(empty)

    def test_directory_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ImageError, match="not a file"):
            _load_from_path(tmp_path)

    def test_corrupted_file_raises(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.png"
        bad.write_bytes(b"not a real image at all")
        with pytest.raises(ImageError, match="Could not read"):
            _load_from_path(bad)


class TestLoadFromPil:
    @pytest.fixture(autouse=True)
    def _check_pil(self) -> None:
        pytest.importorskip("PIL")

    def test_rgb_pil_converts_to_bgr(self) -> None:
        from PIL import Image as PILImage

        pil_img = PILImage.new("RGB", (100, 100), color=(255, 0, 0))
        from blitzid._image import _load_from_pil

        result = _load_from_pil(pil_img)
        assert isinstance(result, np.ndarray)
        assert len(result.shape) == 3
        assert result.shape[2] == 3

    def test_grayscale_pil_converts_to_bgr(self) -> None:
        from PIL import Image as PILImage

        pil_img = PILImage.new("L", (100, 100), color=128)
        from blitzid._image import _load_from_pil

        result = _load_from_pil(pil_img)
        assert isinstance(result, np.ndarray)
        assert len(result.shape) == 3
        assert result.shape[2] == 3

    def test_bilevel_pil_converts_to_bgr(self) -> None:
        from PIL import Image as PILImage

        from blitzid._image import _load_from_pil

        pil_img = PILImage.new("1", (100, 100), color=1)
        result = _load_from_pil(pil_img)
        assert result.shape == (100, 100, 3)

    def test_palette_pil_uses_palette_colors(self) -> None:
        from PIL import Image as PILImage

        from blitzid._image import _load_from_pil

        pil_img = PILImage.new("P", (100, 100))
        pil_img.putpalette([255, 0, 0] + [0] * 765)
        result = _load_from_pil(pil_img)
        np.testing.assert_array_equal(result[0, 0], [0, 0, 255])

    def test_rgba_pil_converts_to_bgr(self) -> None:
        from PIL import Image as PILImage

        from blitzid._image import _load_from_pil

        pil_img = PILImage.new("RGBA", (100, 100), color=(10, 20, 30, 40))
        result = _load_from_pil(pil_img)
        np.testing.assert_array_equal(result[0, 0], [30, 20, 10])


class TestEncodedPreflight:
    def test_oversized_header_is_rejected_before_decode(
        self, png_header_factory: Callable[[int, int], bytes]
    ) -> None:
        from blitzid._image import preflight_encoded_image

        with pytest.raises(ImageError, match="MP"):
            preflight_encoded_image(png_header_factory(8000, 8000))

    def test_oversized_header_path_is_rejected_before_decode(
        self, tmp_path: Path, png_header_factory: Callable[[int, int], bytes]
    ) -> None:
        path = tmp_path / "bomb.png"
        path.write_bytes(png_header_factory(8000, 8000))
        with pytest.raises(ImageError, match="MP"):
            _load_from_path(path)

    def test_corrupt_encoded_bytes_raise_image_error(self) -> None:
        from blitzid._image import preflight_encoded_image

        with pytest.raises(ImageError, match="Could not read image"):
            preflight_encoded_image(b"not an image")
