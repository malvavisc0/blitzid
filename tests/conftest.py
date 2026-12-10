"""Shared test fixtures for the blitzid test suite."""

from __future__ import annotations

import importlib.util
import io
import struct
import zlib
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import cv2
import numpy as np
import pytest

_CANVAS = (1240, 820)


def _synthetic_document(
    width: int = 983,
    height: int = 620,
    rotation: float = 0.0,
    mean: float = 110.0,
    blur: float = 0.0,
    skew: float = 0.0,
) -> np.ndarray:
    """Draw a noisy document patch onto a light background canvas."""
    rng = np.random.default_rng(7)
    patch = np.clip(rng.normal(mean, 30, (height, width, 3)), 0, 255).astype(np.uint8)
    cv2.putText(patch, "SPECIMEN", (60, height // 2), 0, 2.0, (240, 240, 240), 4)
    cv2.rectangle(
        patch, (width - 250, height - 200), (width - 60, height - 60), (10, 10, 10), 8
    )
    if blur:
        patch = cv2.GaussianBlur(patch, (0, 0), blur)

    center = (_CANVAS[0] / 2, _CANVAS[1] / 2)
    corners = np.array(
        [
            [-width / 2, -height / 2],
            [width / 2, -height / 2],
            [width / 2, height / 2],
            [-width / 2, height / 2],
        ],
        dtype=np.float64,
    )
    corners[2] += [skew * width / 2, skew * height / 2]
    rot = cv2.getRotationMatrix2D((0, 0), rotation, 1.0)
    corners = (rot[:, :2] @ corners.T).T + center
    src = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, corners.astype(np.float32))
    return cv2.warpPerspective(patch, matrix, _CANVAS, borderValue=(235, 235, 235))


@pytest.fixture
def synthetic_document() -> Callable[..., np.ndarray]:
    """Factory for synthetic document images (see ``_synthetic_document``)."""
    return _synthetic_document


@pytest.fixture
def smoke_module() -> Callable[[str], ModuleType]:
    """Load a smoke script without running its model-backed entry point."""

    def load(name: str) -> ModuleType:
        path = Path(__file__).parent.parent / "scripts" / f"{name}_smoke.py"
        spec = importlib.util.spec_from_file_location(f"{name}_smoke", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load


@pytest.fixture
def pdf_factory() -> Callable[..., bytes]:
    """Factory for synthetic blank PDFs (no text, no PII)."""

    def make(n_pages: int = 1, width: float = 200.0, height: float = 100.0) -> bytes:
        import pypdfium2 as pdfium

        document = pdfium.PdfDocument.new()
        for _ in range(n_pages):
            document.new_page(width, height)
        buffer = io.BytesIO()
        document.save(buffer)
        document.close()
        return buffer.getvalue()

    return make


@pytest.fixture
def png_header_factory() -> Callable[[int, int], bytes]:
    """Factory for valid PNGs with only IHDR/IEND (header checks, no pixels)."""

    def make(width: int, height: int) -> bytes:
        def chunk(kind: bytes, data: bytes) -> bytes:
            return (
                struct.pack(">I", len(data))
                + kind
                + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
            )

        ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")

    return make
