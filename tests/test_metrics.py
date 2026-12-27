"""
Metrics logging tests -> run with: python -m unittest discover tests

Claude and ChromaDB are mocked, so these make no API calls.
"""

import json
import unittest
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

import src.app as app_module
from src.metrics import cost_usd
from src.rate_limit import RateLimiter

QUESTION = "Who was Hannibal Barca?"
FAKE_IP = "203.0.113.7"


def fake_usage(**extra):
    return SimpleNamespace(
        input_tokens=2000, output_tokens=300,
        cache_read_input_tokens=None, cache_creation_input_tokens=None, **extra,
    )


class MetricsLogTests(unittest.TestCase):
    def setUp(self):
        fake_client = mock.MagicMock()
        # /query
        fake_client.messages.create.return_value = SimpleNamespace(
            content=[SimpleNamespace(text="An answer [1]")], usage=fake_usage(),
        )
        # /stream
        stream_ctx = fake_client.messages.stream.return_value.__enter__.return_value
        stream_ctx.text_stream = iter(["An ", "answer [1]"])
        stream_ctx.get_final_message.return_value = SimpleNamespace(usage=fake_usage())

        patches = [
            mock.patch.object(app_module, "rate_limiter", RateLimiter(per_ip_hour=100, global_day=100)),
            mock.patch.object(app_module, "anthropic_client", fake_client),
            mock.patch.object(app_module, "prepare", return_value=([], ["notes.pdf"], "system", [], 12.3)),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.client = TestClient(app_module.app)

    def ask(self, path):
        with self.assertLogs("clio.metrics", level="INFO") as logs:
            res = self.client.post(path, json={"question": QUESTION}, headers={"X-Forwarded-For": FAKE_IP})
            res.read()  # finish the stream so the generator logs
        self.assertEqual(res.status_code, 200)
        self.assertEqual(len(logs.records), 1, "exactly one metrics line per question")
        record = logs.records[0]
        self.assertEqual(record.levelname, "INFO")
        return record.getMessage(), json.loads(record.getMessage())

    def check_common(self, raw, line):
        self.assertEqual(line["event"], "question_metrics")
        self.assertEqual(line["severity"], "INFO")
        self.assertEqual(line["model"], "claude-haiku-4-5-20251001")
        self.assertEqual(line["k"], app_module.N_RESULTS)
        self.assertEqual(line["retrieval_ms"], 12.3)
        self.assertGreaterEqual(line["total_ms"], 0)
        self.assertEqual((line["input_tokens"], line["output_tokens"]), (2000, 300))
        # 2000 x $1/M + 300 x $5/M
        self.assertEqual(line["cost_usd"], 0.0035)
        # never the question or the caller's IP
        self.assertNotIn("Hannibal", raw)
        self.assertNotIn(FAKE_IP, raw)
        self.assertNotIn("cache_read_input_tokens", line)

    def test_stream_emits_metrics_line(self):
        raw, line = self.ask("/stream")
        self.check_common(raw, line)
        self.assertEqual(line["endpoint"], "/stream")
        self.assertIsNotNone(line["ttft_ms"])
        self.assertIsNotNone(line["model_ttft_ms"])
        self.assertLessEqual(line["model_ttft_ms"], line["ttft_ms"])
        self.assertLessEqual(line["ttft_ms"], line["total_ms"])

    def test_query_emits_metrics_line(self):
        raw, line = self.ask("/query")
        self.check_common(raw, line)
        self.assertEqual(line["endpoint"], "/query")
        # non-streaming -> no first-token time
        self.assertIsNone(line["ttft_ms"])
        self.assertIsNone(line["model_ttft_ms"])

    def test_rate_limited_request_logs_nothing(self):
        app_module.rate_limiter = RateLimiter(per_ip_hour=0, global_day=100)
        with self.assertNoLogs("clio.metrics", level="INFO"):
            res = self.client.post("/query", json={"question": QUESTION})
        self.assertEqual(res.status_code, 429)


class RetrievalKTests(unittest.TestCase):
    def test_default_k_is_8_and_env_overrides_it(self):
        from src.query import retrieval_k
        self.assertEqual(retrieval_k({}), 8)
        self.assertEqual(retrieval_k({"CLIO_RETRIEVAL_K": "5"}), 5)


class CostTests(unittest.TestCase):
    def test_cache_tokens_are_priced(self):
        counts = {"input_tokens": 1000, "output_tokens": 100,
                  "cache_read_input_tokens": 10_000, "cache_creation_input_tokens": 2000}
        # 1000x1 + 100x5 + 10000x0.10 + 2000x1.25 = 5000 -> $0.005
        self.assertEqual(cost_usd("claude-haiku-4-5-20251001", counts), 0.005)

    def test_unknown_model_has_no_cost(self):
        self.assertIsNone(cost_usd("some-other-model", {"input_tokens": 1, "output_tokens": 1}))


if __name__ == "__main__":
    unittest.main()
