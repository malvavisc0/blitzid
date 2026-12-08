"""Shared fixtures for the web test suite."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture
def schema_file(tmp_path: Path) -> Path:
    path = tmp_path / "openapi.json"
    path.write_text(
        json.dumps(
            {
                "openapi": "3.1.0",
                "info": {"title": "BlitzID API", "version": "9.9.9"},
                "paths": {},
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def client(schema_file: Path) -> TestClient:
    return TestClient(
        create_app(
            Settings(
                openapi_path=schema_file,
                environment="test",
                version="9.9.9",
                database_url="sqlite+pysqlite:///:memory:",
                session_secret="test-session-secret",
                app_base_url="http://testserver",
            )
        )
    )
