"""
Rate limit tests -> run with: python -m unittest discover tests

Claude and ChromaDB are mocked, so these make no API calls.
"""

import unittest
from types import SimpleNamespace
from datetime import datetime, timezone
from unittest import mock

from fastapi.testclient import TestClient

import src.app as app_module
from src.rate_limit import GLOBAL_MESSAGE, PER_IP_MESSAGE, RateLimited, RateLimiter


class FakeClock:
    def __init__(self, start):
        self.now = start

    def __call__(self):
        return self.now


# 2026-03-01 12:00 UTC
NOON = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc).timestamp()


class RateLimiterTests(unittest.TestCase):
    def test_per_ip_limit(self):
        clock = FakeClock(NOON)
        limiter = RateLimiter(per_ip_hour=10, global_day=200, clock=clock)
        for _ in range(10):
            limiter.check("1.1.1.1")
        with self.assertRaises(RateLimited) as ctx:
            limiter.check("1.1.1.1")
        self.assertEqual(ctx.exception.message, PER_IP_MESSAGE)
        # another IP is unaffected
        limiter.check("2.2.2.2")

    def test_per_ip_window_rolls(self):
        clock = FakeClock(NOON)
        limiter = RateLimiter(per_ip_hour=2, global_day=200, clock=clock)
        limiter.check("1.1.1.1")
        clock.now += 1800
        limiter.check("1.1.1.1")
        with self.assertRaises(RateLimited) as ctx:
            limiter.check("1.1.1.1")
        # the oldest hit expires in 30 minutes
        self.assertAlmostEqual(ctx.exception.retry_after, 1801, delta=1)
        clock.now += 1800  # first hit is now an hour old
        limiter.check("1.1.1.1")

    def test_global_limit_and_midnight_reset(self):
        clock = FakeClock(NOON)
        limiter = RateLimiter(per_ip_hour=10, global_day=3, clock=clock)
        for i in range(3):
            limiter.check(f"10.0.0.{i}")
        with self.assertRaises(RateLimited) as ctx:
            limiter.check("10.0.0.99")
        self.assertEqual(ctx.exception.message, GLOBAL_MESSAGE)
        # 12 hours until midnight UTC
        self.assertAlmostEqual(ctx.exception.retry_after, 12 * 3600, delta=1)
        clock.now += 12 * 3600  # 00:00 UTC next day
        limiter.check("10.0.0.99")

    def test_rejected_requests_are_not_counted(self):
        clock = FakeClock(NOON)
        limiter = RateLimiter(per_ip_hour=1, global_day=2, clock=clock)
        limiter.check("1.1.1.1")
        for _ in range(5):
            with self.assertRaises(RateLimited):
                limiter.check("1.1.1.1")  # per-IP rejections don't use global quota
        limiter.check("2.2.2.2")

    def test_from_env(self):
        with mock.patch.dict("os.environ", {"RATE_LIMIT_PER_IP_HOUR": "3", "RATE_LIMIT_GLOBAL_DAY": "7"}):
            limiter = RateLimiter.from_env()
        self.assertEqual((limiter.per_ip_hour, limiter.global_day), (3, 7))
        with mock.patch.dict("os.environ", {}, clear=True):
            limiter = RateLimiter.from_env()
        self.assertEqual((limiter.per_ip_hour, limiter.global_day), (10, 200))


class EndpointTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock(NOON)
        self.limiter = RateLimiter(per_ip_hour=2, global_day=3, clock=self.clock)

        fake_client = mock.MagicMock()
        fake_client.messages.create.return_value.content = [mock.Mock(text="An answer [1]")]
        stream_ctx = fake_client.messages.stream.return_value.__enter__.return_value
        stream_ctx.text_stream = iter(["An answer"])
        # real numbers, so the metrics line can be serialized
        usage = SimpleNamespace(input_tokens=100, output_tokens=10, cache_read_input_tokens=None, cache_creation_input_tokens=None)
        fake_client.messages.create.return_value.usage = usage
        stream_ctx.get_final_message.return_value.usage = usage

        patches = [
            mock.patch.object(app_module, "rate_limiter", self.limiter),
            # metrics logging has its own tests -> keep this output quiet
            mock.patch.object(app_module.metrics, "log_question_metrics"),
            mock.patch.object(app_module, "anthropic_client", fake_client),
            mock.patch.object(app_module, "prepare", return_value=([], ["notes.pdf"], "system", [], 1.0)),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.client = TestClient(app_module.app)

    def ask(self, path="/query", xff=None):
        headers = {"X-Forwarded-For": xff} if xff else {}
        return self.client.post(path, json={"question": "Who was Hannibal?"}, headers=headers)

    def test_per_ip_429(self):
        self.assertEqual(self.ask(xff="9.9.9.9").status_code, 200)
        self.assertEqual(self.ask(path="/stream", xff="9.9.9.9").status_code, 200)
        res = self.ask(xff="9.9.9.9")
        self.assertEqual(res.status_code, 429)
        self.assertEqual(res.json(), {"error": "rate_limited", "message": PER_IP_MESSAGE})
        self.assertIn("retry-after", res.headers)

    def test_global_429(self):
        for i in range(3):
            self.assertEqual(self.ask(xff=f"8.8.8.{i}").status_code, 200)
        res = self.ask(path="/stream", xff="8.8.8.200")
        self.assertEqual(res.status_code, 429)
        self.assertEqual(res.json()["message"], GLOBAL_MESSAGE)

    def test_uses_last_forwarded_for_entry(self):
        # a caller rotating a forged first entry is still one IP
        self.assertEqual(self.ask(xff="1.0.0.1, 5.5.5.5").status_code, 200)
        self.assertEqual(self.ask(xff="1.0.0.2, 5.5.5.5").status_code, 200)
        self.assertEqual(self.ask(xff="1.0.0.3, 5.5.5.5").status_code, 429)

    def test_falls_back_to_client_host(self):
        self.assertEqual(self.ask().status_code, 200)
        self.assertEqual(self.ask().status_code, 200)
        self.assertEqual(self.ask().status_code, 429)
        self.assertIn("testclient", self.limiter._ip_hits)

    def test_invalid_body_not_counted(self):
        for _ in range(5):
            self.assertEqual(self.client.post("/query", json={}).status_code, 422)
        self.assertEqual(self.ask().status_code, 200)

    def test_static_page_not_limited(self):
        for _ in range(5):
            self.ask(xff="7.7.7.7")
        self.assertEqual(self.client.get("/", headers={"X-Forwarded-For": "7.7.7.7"}).status_code, 200)


if __name__ == "__main__":
    unittest.main()
