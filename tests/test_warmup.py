"""
Startup warm-up test -> run with: python -m unittest discover tests

retrieve() and Claude are mocked, so this touches neither ChromaDB nor the API.
"""

import json
import unittest
from unittest import mock

from fastapi.testclient import TestClient

import src.app as app_module


class WarmupTests(unittest.TestCase):
    def test_warmup_runs_one_retrieval_before_serving(self):
        fake_client = mock.MagicMock()
        with mock.patch.object(app_module, "retrieve", return_value=("", [])) as fake_retrieve, \
             mock.patch.object(app_module, "anthropic_client", fake_client), \
             self.assertLogs("clio.metrics", level="INFO") as logs:
            # entering the client runs the lifespan startup, like uvicorn does before opening the port
            with TestClient(app_module.app) as client:
                self.assertEqual(fake_retrieve.call_count, 1, "warm-up ran before the first request")
                self.assertEqual(client.get("/").status_code, 200)

        fake_retrieve.assert_called_once_with("warm up")
        fake_client.messages.create.assert_not_called()
        fake_client.messages.stream.assert_not_called()
        line = json.loads(logs.records[0].getMessage())
        self.assertEqual(line["event"], "warmup")
        self.assertGreaterEqual(line["warmup_ms"], 0)


if __name__ == "__main__":
    unittest.main()
