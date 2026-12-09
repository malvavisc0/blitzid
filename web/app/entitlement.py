"""Pure entitlement rule mirrored by the API's cached-key check.

The web dashboard and the API enforce the same plan/status/cancellation
rule from separate packages. Keep this predicate dependency-free so the
API contract test can compare both implementations.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Final

ACTIVE_STATUSES: Final = frozenset({"active", "trialing"})

#: Slack for renewal events still in flight: Stripe delivers the
#: updated subscription around the period boundary, so access must not
#: drop while that event is on its way. Past the buffer a subscription
#: that never renewed fails closed instead of staying open forever on a
#: lost or unprocessed event.
RENEWAL_BUFFER: Final = timedelta(hours=1)


def entitled(
    status: str | None,
    cancel_at: datetime | None,
    grace_until: datetime | None,
    current_period_end: datetime | None,
    now: datetime,
) -> bool:
    """Return whether a subscription status grants access at ``now``.

    Args:
        status: Stripe subscription status snapshot.
        cancel_at: Scheduled cancellation instant, if any; the
            subscription stays usable until then.
        grace_until: Instant until which a ``past_due`` subscription is
            still granted access.
        current_period_end: Last billing period end Stripe reported.
            ``active``/``trialing`` keep access until one
            :data:`RENEWAL_BUFFER` past it; ``None`` means unknown and
            the status rules alone decide.
        now: Current UTC instant.

    Returns:
        Whether the record grants access at ``now``.
    """
    if cancel_at is not None and cancel_at <= now:
        return False
    if status not in ACTIVE_STATUSES:
        return status == "past_due" and grace_until is not None and grace_until > now
    if current_period_end is None:
        return True
    return now <= current_period_end + RENEWAL_BUFFER
