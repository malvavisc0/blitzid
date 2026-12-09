"""Canonical route paths for the versioned HTTP API.

Every endpoint lives under :data:`API_PREFIX`; the hosted API serves
them at ``https://api.blitzid.io/v1/...``. Centralizing the paths keeps
route registration, quota accounting, activity metrics, and the
OpenAPI examples on the same prefix.
"""

from __future__ import annotations

API_PREFIX = "/v1"

ANALYZE_ROUTE = f"{API_PREFIX}/analyze"
JOB_ROUTE = f"{API_PREFIX}/jobs/{{job_id}}"
CROP_ROUTE = f"{API_PREFIX}/crop"
VERIFY_ROUTE = f"{API_PREFIX}/verify"
LIVENESS_CHALLENGE_ROUTE = f"{API_PREFIX}/liveness/challenge"
LIVENESS_SESSION_ROUTE = f"{API_PREFIX}/liveness/session"
HEALTH_ROUTE = f"{API_PREFIX}/health"

#: Job polls and health checks are infrastructure, not metered API work:
#: neither is recorded in the activity metrics.
ANALYTICS_EXCLUDED_ROUTES = frozenset({JOB_ROUTE, HEALTH_ROUTE})
#: Polling a job is part of the submit-poll-claim contract, not billable
#: work: it consumes no quota and is never recorded as usage. It stays
#: rate limited as the anti-abuse dial.
UNMETERED_ENDPOINTS = frozenset({JOB_ROUTE})
