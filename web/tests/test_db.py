"""Database wiring: SQLite must enforce foreign keys like Postgres."""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy.exc import IntegrityError

from app.db import Database
from app.models import Membership


def test_sqlite_rejects_rows_with_unknown_foreign_keys() -> None:
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_all()
    with database.session_factory() as db:
        db.add(Membership(org_id=uuid.uuid4(), user_id=uuid.uuid4(), role="owner"))
        with pytest.raises(IntegrityError):
            db.flush()
