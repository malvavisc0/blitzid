"""Tests for the DocAligner heatmap helpers (no model or network)."""

from __future__ import annotations

import numpy as np
import pytest

from blitzid import ModelError
from blitzid.reading._docaligner import (
    DOCALIGNER_INPUT_SIZE,
    _points_from_heatmaps,
    _preprocess,
)


def _heatmaps(centers: list[tuple[int, int]]) -> np.ndarray:
    heatmaps = np.zeros((4, 64, 64), dtype=np.float32)
    for index, (x, y) in enumerate(centers):
        heatmaps[index, y - 2 : y + 3, x - 2 : x + 3] = 0.9
    return heatmaps


def test_preprocess_returns_normalized_chw_blob() -> None:
    image = np.full((100, 200, 3), 255, dtype=np.uint8)
    blob = _preprocess(image)
    assert blob.shape == (1, 3, *DOCALIGNER_INPUT_SIZE)
    assert blob.dtype == np.float32
    assert blob.max() == pytest.approx(1.0)


def test_points_use_each_channels_largest_component() -> None:
    centers = [(10, 10), (50, 10), (50, 50), (10, 50)]
    heatmaps = _heatmaps(centers)
    for index in range(4):
        heatmaps[index, 30:32, 30:32] = 0.9
    points = _points_from_heatmaps(heatmaps, 64, 64)
    assert points is not None
    assert len(points) == 4
    for point, center in zip(points, centers, strict=True):
        assert point[0] == pytest.approx(center[0], abs=1.0)
        assert point[1] == pytest.approx(center[1], abs=1.0)


def test_points_scale_to_large_image_coordinates() -> None:
    centers = [(10, 10), (50, 10), (50, 50), (10, 50)]
    points = _points_from_heatmaps(_heatmaps(centers), 4096, 2048)
    assert points is not None
    for point, center in zip(points, centers, strict=True):
        expected_x = (center[0] + 0.5) * 4096 / 64 - 0.5
        expected_y = (center[1] + 0.5) * 2048 / 64 - 0.5
        assert point[0] == pytest.approx(expected_x, abs=2.0)
        assert point[1] == pytest.approx(expected_y, abs=2.0)


def test_missing_channel_returns_none() -> None:
    heatmaps = _heatmaps([(10, 10), (50, 10), (50, 50), (10, 50)])
    heatmaps[2] = 0.0
    assert _points_from_heatmaps(heatmaps, 64, 64) is None


def test_non_finite_output_raises() -> None:
    heatmaps = _heatmaps([(10, 10), (50, 10), (50, 50), (10, 50)])
    heatmaps[0, 0, 0] = np.nan
    with pytest.raises(ModelError, match="non-finite"):
        _points_from_heatmaps(heatmaps, 64, 64)
