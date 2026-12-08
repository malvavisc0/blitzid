"""Legal pages: drafts at the canonical routes outside production."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _flat(text: str) -> str:
    return " ".join(text.split())


def _assert_operator_identity(text: str) -> None:
    assert "Teneq Consulting LLC" in text
    assert "Mailing address" in text
    assert "30 N Gould St Ste N" in text
    assert "Sheridan, WY 82801" in text
    assert "hello@blitzid.io" in text
    assert "sales@blitzid.io" not in text


def _assert_privacy_draft_claims(text: str) -> None:
    assert "Draft for operator and legal review" in text
    assert "Draft note" in text
    assert "740 ILCS 14" in text
    assert "Requesty" in text
    assert "up to 15 minutes" in text
    assert "self-hosted" in text.lower()


def _assert_terms_draft_claims(text: str) -> None:
    assert "Draft note" in text
    assert "MIT License" in text
    assert "$5/month" in text
    assert "$19/month" in text
    assert "automatically" in text.lower()
    assert "Wyoming" in text
    assert "genuine" in text
    assert "no service level agreement applies" in text.lower()


def test_privacy_draft_renders_at_privacy(client: TestClient) -> None:
    response = client.get("/privacy")
    assert response.status_code == 200
    text = _flat(response.text)
    _assert_operator_identity(text)
    _assert_privacy_draft_claims(text)
    assert 'name="robots" content="noindex"' in response.text


def test_terms_draft_renders_at_terms(client: TestClient) -> None:
    response = client.get("/terms")
    assert response.status_code == 200
    text = _flat(response.text)
    _assert_operator_identity(text)
    _assert_terms_draft_claims(text)


def test_draft_routes_removed(client: TestClient) -> None:
    for path in ("/drafts/privacy", "/drafts/terms"):
        assert client.get(path).status_code == 404


def test_production_keeps_placeholder(schema_file: Path) -> None:
    client = TestClient(
        create_app(
            Settings(
                openapi_path=schema_file,
                environment="production",
                version="9.9.9",
                database_url="sqlite+pysqlite:///:memory:",
                session_secret="test-session-secret",
                app_base_url="https://blitzid.io",
                secure_cookies=True,
            )
        )
    )
    for path in ("/privacy", "/terms"):
        response = client.get(path)
        assert response.status_code == 200
        assert "This page is being finalized" in response.text
        assert "Teneq Consulting LLC" not in response.text
