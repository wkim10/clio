"""
Per-question metrics -> one structured JSON log line per answered question.

The line never includes the question text or the client IP.
On Cloud Run, a JSON line on stdout becomes a structured log entry,
and its "severity" field sets the entry's severity.
"""

import json
import logging
import sys
import time

# $ per 1M tokens, keyed by the model ID the app sends
# source: https://platform.claude.com/docs/en/about-claude/pricing (checked 2026-12-26)
PRICES_PER_MTOK = {
    "claude-haiku-4-5-20251001": {
        "input": 1.00,
        "output": 5.00,
        "cache_write": 1.25,  # 5-minute cache writes (the default cache duration)
        "cache_read": 0.10,
    },
}

logger = logging.getLogger("clio.metrics")
logger.setLevel(logging.INFO)
# own handler that prints just the JSON -> independent of LOG_LEVEL and the root log format
logger.propagate = False
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)


def now():
    return time.perf_counter()


def ms_since(start, end=None):
    """Milliseconds between two now() readings, rounded to 0.1 ms."""
    return round(((end if end is not None else now()) - start) * 1000, 1)


def usage_counts(usage):
    """Token counts from a Claude response's usage -> cache fields only when present."""
    counts = {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens}
    if getattr(usage, "cache_read_input_tokens", None):
        counts["cache_read_input_tokens"] = usage.cache_read_input_tokens
    if getattr(usage, "cache_creation_input_tokens", None):
        counts["cache_creation_input_tokens"] = usage.cache_creation_input_tokens
    return counts


def cost_usd(model, counts):
    """Dollar cost of one Claude call, or None when the model isn't in the price table."""
    prices = PRICES_PER_MTOK.get(model)
    if prices is None:
        return None
    total = (
        counts["input_tokens"] * prices["input"]
        + counts["output_tokens"] * prices["output"]
        + counts.get("cache_read_input_tokens", 0) * prices["cache_read"]
        + counts.get("cache_creation_input_tokens", 0) * prices["cache_write"]
    )
    return round(total / 1_000_000, 6)


def log_event(event, **fields):
    """Log one JSON line for a non-question event (e.g. the startup warm-up)."""
    logger.info(json.dumps({"severity": "INFO", "event": event, **fields}))


def log_question_metrics(*, endpoint, model, k, ttft_ms, retrieval_ms, model_ttft_ms, total_ms, usage):
    """Log ONE JSON line for a finished question."""
    counts = usage_counts(usage)
    logger.info(json.dumps({
        "severity": "INFO",
        "event": "question_metrics",
        "endpoint": endpoint,
        "model": model,
        "k": k,
        "ttft_ms": ttft_ms,
        "retrieval_ms": retrieval_ms,
        "model_ttft_ms": model_ttft_ms,
        "total_ms": total_ms,
        **counts,
        "cost_usd": cost_usd(model, counts),
    }))
