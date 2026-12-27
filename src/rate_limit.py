"""
In-memory rate limits for the question endpoints.

- Per IP: at most RATE_LIMIT_PER_IP_HOUR questions in any rolling hour (default 10)
- Global: at most RATE_LIMIT_GLOBAL_DAY questions per UTC day across everyone (default 200)

Counts live in this process only -> they reset when the instance restarts
(including Cloud Run scaling to zero) and aren't shared between instances.
"""

import logging
import os
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone

logger = logging.getLogger("clio.rate_limit")

HOUR_SECONDS = 3600

# sweep idle IPs once the table gets this big, so memory stays bounded
MAX_TRACKED_IPS = 10_000

PER_IP_MESSAGE = "Clio is resting. Try again in a bit."
GLOBAL_MESSAGE = "Clio is resting for today. Try again tomorrow."


def client_ip(request):
    """
    The caller's IP address.

    Uses the LAST entry of X-Forwarded-For: the proxy in front of us appends the address it saw,
    while earlier entries come from the caller and can be forged.
    Falls back to the socket address when the header is missing (local runs).
    """
    forwarded = request.headers.get("x-forwarded-for")
    logger.debug("X-Forwarded-For: %r", forwarded)
    if forwarded:
        entries = [entry.strip() for entry in forwarded.split(",") if entry.strip()]
        if entries:
            return entries[-1]
    return request.client.host if request.client else "unknown"


class RateLimited(Exception):
    """Raised when a question is over a limit -> app.py turns it into a 429."""

    def __init__(self, message, retry_after):
        super().__init__(message)
        self.message = message
        # whole seconds until a retry could succeed, for the Retry-After header
        self.retry_after = max(1, int(retry_after) + 1)


class RateLimiter:
    def __init__(self, per_ip_hour, global_day, clock=time.time):
        self.per_ip_hour = per_ip_hour
        self.global_day = global_day
        # injectable so tests can move time forward
        self.clock = clock
        self._lock = threading.Lock()
        self._ip_hits = {}  # ip -> deque of timestamps in the last hour
        self._day = None  # UTC date the global count belongs to
        self._day_count = 0

    @classmethod
    def from_env(cls):
        return cls(
            per_ip_hour=int(os.environ.get("RATE_LIMIT_PER_IP_HOUR", "10")),
            global_day=int(os.environ.get("RATE_LIMIT_GLOBAL_DAY", "200")),
        )

    def check(self, ip):
        """Record one question from ip, or raise RateLimited without recording it."""
        # the endpoints run in a thread pool -> the lock keeps check-and-record atomic
        with self._lock:
            now = self.clock()
            today = datetime.fromtimestamp(now, timezone.utc).date()

            # a new UTC day resets the global count
            if today != self._day:
                self._day = today
                self._day_count = 0

            hits = self._ip_hits.get(ip)
            if hits is None:
                hits = deque()
            # drop hits older than an hour -> a rolling window, not a fixed clock hour
            while hits and hits[0] <= now - HOUR_SECONDS:
                hits.popleft()

            if len(hits) >= self.per_ip_hour:
                # a limit of 0 means no hits to wait out -> retry after a full hour
                wait = hits[0] + HOUR_SECONDS - now if hits else HOUR_SECONDS
                raise RateLimited(PER_IP_MESSAGE, wait)

            if self._day_count >= self.global_day:
                midnight = datetime.combine(today + timedelta(days=1), datetime.min.time(), timezone.utc)
                raise RateLimited(GLOBAL_MESSAGE, midnight.timestamp() - now)

            hits.append(now)
            self._ip_hits[ip] = hits
            self._day_count += 1

            if len(self._ip_hits) > MAX_TRACKED_IPS:
                self._sweep(now)

    def _sweep(self, now):
        """Forget IPs with no hits in the last hour."""
        for ip in list(self._ip_hits):
            if self._ip_hits[ip][-1] <= now - HOUR_SECONDS:
                del self._ip_hits[ip]
