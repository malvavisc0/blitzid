"""Public page tests: templates render, routes resolve, schema is served."""

from __future__ import annotations

import json
from html import unescape
from pathlib import Path
from urllib.robotparser import RobotFileParser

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


def test_landing_renders(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "You keep the rules" in response.text
    assert "/static/passport-specimen.webp" in response.text
    assert 'href="/docs">Read the docs</a>' in response.text
    assert 'href="#pricing">View hosted plans</a>' in response.text
    assert 'id="pricing"' in response.text
    assert "<span>Hosted plans from $5/month</span>" in response.text
    assert 'id="developers-title">Submit, poll, save</h2>' in response.text
    lead = response.text.split('<p class="lead">', 1)[1].split("</p>", 1)[0]
    assert " ".join(lead.split()) == (
        "Extract names, document numbers, and expiry dates from passports, "
        "ID cards, and driver's licenses as JSON."
    )
    assert (
        "MRZ check digits test whether the encoded fields are consistent, "
        "not whether the document is genuine."
    ) in " ".join(response.text.split())
    assert '<section class="retention-panel" aria-labelledby="retention-title">' in (
        response.text
    )
    assert "What gets stored" in response.text
    assert 'id="faq"' in response.text
    assert '<ol class="retention">' in response.text
    assert (
        'href="mailto:sales@blitzid.io?subject=BlitzID%20Enterprise"' in response.text
    )
    footer = response.text.split('<footer class="site-footer">', 1)[1]
    assert footer.lstrip().startswith('<div class="container footer-grid">')
    assert "mailto:" not in footer
    assert 'href="/docs">Docs</a>' in footer
    assert 'href="/#pricing">Pricing</a>' in footer
    assert 'href="https://github.com/malvavisc0/blitzid#http-api"' not in response.text
    assert "{{" not in response.text


def test_docs_render_the_interactive_reference(client: TestClient) -> None:
    response = client.get("/docs")
    assert response.status_code == 200
    assert "/static/scalar.js" in response.text
    assert 'src="/static/docs.js"' in response.text
    docs_js = client.get("/static/docs.js")
    assert docs_js.status_code == 200
    assert 'url: "/openapi.json"' in docs_js.text
    assert 'showDeveloperTools: "never"' in docs_js.text
    assert '<header class="site-header">' not in response.text
    assert 'class="skip-link"' not in response.text
    assert "{{" not in response.text


@pytest.mark.parametrize(
    ("path", "title", "description"),
    [
        (
            "/",
            "ID Document Extraction API | BlitzID",
            "Extract names, document numbers, and expiry dates from passports, "
            "ID cards, and driver's licenses as JSON. Use the hosted API or self-host.",
        ),
        (
            "/docs",
            "BlitzID API docs",
            "Get started with the BlitzID API. See authentication, request examples, "
            "error responses, and the interactive OpenAPI reference.",
        ),
    ],
)
def test_public_share_metadata(
    client: TestClient, path: str, title: str, description: str
) -> None:
    response = client.get(path, params={"ref": "share"}, headers={"host": "internal"})
    assert response.status_code == 200
    head = unescape(" ".join(response.text.split("</head>", 1)[0].split()))
    assert f"<title>{title}</title>" in head
    assert f'<meta name="description" content="{description}"' in head
    assert f'<link rel="canonical" href="http://testserver{path}"' in head
    assert f'<meta property="og:url" content="http://testserver{path}"' in head
    assert 'name="robots"' not in head
    assert '<meta name="twitter:card" content="summary_large_image"' in head
    fields = {
        "title": title,
        "description": description,
        "image": "http://testserver/static/og.png?v=2",
        "image:alt": (
            "BlitzID extracts a document number from a specimen passport "
            "and returns it as JSON."
        ),
    }
    for field, value in fields.items():
        assert head.count(f'property="og:{field}" content="{value}"') == 1
        assert head.count(f'name="twitter:{field}" content="{value}"') == 1
    for field, value in (("type", "image/png"), ("width", "1200"), ("height", "630")):
        assert f'property="og:image:{field}" content="{value}"' in head


def test_share_image_is_a_large_png(client: TestClient) -> None:
    response = client.get("/static/og.png?v=2")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(response.content) < 5_000_000
    assert int.from_bytes(response.content[16:20], "big") == 1200
    assert int.from_bytes(response.content[20:24], "big") == 630


def test_reference_endpoint_is_removed(client: TestClient) -> None:
    assert client.get("/reference").status_code == 404


def test_login_preview(client: TestClient) -> None:
    response = client.get("/login")
    assert response.status_code == 200
    header = response.text.split("</header>", 1)[0]
    assert '<header class="site-header">' in header
    assert 'href="/" aria-label="BlitzID home"' in header
    assert '<nav class="nav-menu"' in header
    assert 'href="/docs">API docs</a>' in header
    assert 'href="/#pricing"' not in header
    assert 'href="/#faq"' not in header
    assert 'href="https://github.com/malvavisc0/blitzid"' not in header
    assert 'href="/login"' not in header
    footer = response.text.split('<footer class="app-footer">', 1)[1]
    assert 'href="https://github.com/malvavisc0/blitzid"' in footer
    assert ">GitHub repository</a>" in footer
    assert 'id="login-title"' in response.text
    assert "Sign-in isn't available on this deployment" in response.text
    assert "/auth/login/" not in response.text
    assert "{{" not in response.text


@pytest.mark.parametrize("path", ["/login", "/privacy", "/terms", "/missing"])
def test_unindexed_pages_omit_share_metadata(client: TestClient, path: str) -> None:
    head = client.get(path).text.split("</head>", 1)[0]
    assert '<meta name="robots" content="noindex" />' in head
    assert 'rel="canonical"' not in head
    assert 'property="og:' not in head
    assert 'name="twitter:' not in head


def test_crawlers_can_read_the_login_noindex(client: TestClient) -> None:
    response = client.get("/robots.txt")
    assert response.status_code == 200
    robots = RobotFileParser()
    robots.parse(response.text.splitlines())
    assert robots.can_fetch("Googlebot", "https://blitzid.io/login")
    assert not robots.can_fetch("Googlebot", "https://blitzid.io/dashboard")
    assert not robots.can_fetch("Googlebot", "https://blitzid.io/billing")


def test_pricing_redirects_to_the_landing_section(client: TestClient) -> None:
    response = client.get("/pricing", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/#pricing"


def test_legal_pages_render(client: TestClient) -> None:
    for path, title in (("/privacy", "Privacy"), ("/terms", "Terms")):
        response = client.get(path)
        assert response.status_code == 200
        assert f"<h1>{title}</h1>" in response.text


def test_openapi_schema_is_served(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["info"]["title"] == "BlitzID API"


def test_openapi_missing_is_a_clear_503(tmp_path: Path) -> None:
    client = TestClient(create_app(Settings(openapi_path=tmp_path / "missing.json")))
    response = client.get("/openapi.json")
    assert response.status_code == 503
    assert "export_openapi.py" in response.json()["detail"]


def test_healthz_reports_build_info(client: TestClient) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "web",
        "version": "9.9.9",
        "environment": "test",
    }


def test_unknown_path_gets_the_branded_404(client: TestClient) -> None:
    response = client.get("/missing")
    assert response.status_code == 404
    assert "Page not found" in response.text
    assert 'href="/docs"' in response.text


def test_security_headers(client: TestClient) -> None:
    response = client.get("/")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    csp = response.headers["content-security-policy"]
    assert "default-src 'self'" in csp
    assert "script-src 'self'" in csp
    assert "object-src 'none'" in csp
    assert "frame-ancestors 'none'" in csp
    assert "https://avatars.githubusercontent.com" in csp
    assert "https://*.googleusercontent.com" in csp


@pytest.mark.parametrize("path", ["/", "/privacy", "/missing"])
def test_public_pages_share_the_signed_out_header(
    client: TestClient, path: str
) -> None:
    response = client.get(path)
    assert response.text.count('<header class="site-header">') == 1
    header = response.text.split("</header>", 1)[0]
    assert 'href="/docs"' not in header
    assert 'href="/#pricing">Pricing</a>' in header
    assert 'href="/#faq">FAQs</a>' in header
    assert 'href="https://github.com/malvavisc0/blitzid"' in header
    assert "<span>GitHub</span>" in header
    assert 'href="/login">Sign in</a>' in header
    assert 'href="/dashboard"' not in header
    assert "csrf_token" not in header
    assert "set-cookie" not in response.headers
    assert response.headers["cache-control"] == "no-store"


def test_favicon_redirects_to_svg(client: TestClient) -> None:
    response = client.get("/favicon.ico", follow_redirects=False)
    assert response.status_code == 308
    assert response.headers["location"] == "/static/favicon.svg"
