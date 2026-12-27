"""
Cited-source tests -> run with: python -m unittest discover tests

Claude and ChromaDB are mocked, so these make no API calls.
"""

import json
import unittest
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

import src.app as app_module
from src.app import cited_sources
from src.rate_limit import RateLimiter

SOURCES = ["data/a.docx", "data/b.docx", "data/c.pdf"]


def shown(answer):
    return [(c["number"], c["source"]) for c in cited_sources(answer, SOURCES)]


class CitedSourcesTests(unittest.TestCase):
    def test_only_cited_sources_with_their_numbers(self):
        # [2] isn't cited -> chip 3 keeps number 3 so it still matches the inline [3]
        self.assertEqual(shown("Rome won at Zama [1]. Hannibal fled [3]."), [(1, "data/a.docx"), (3, "data/c.pdf")])

    def test_all_citation_forms(self):
        self.assertEqual(shown("x [3][1] y [1, 2]"), [(1, "data/a.docx"), (2, "data/b.docx"), (3, "data/c.pdf")])
        self.assertEqual(shown("x [2,3]"), [(2, "data/b.docx"), (3, "data/c.pdf")])

    def test_repeated_citations_listed_once_in_order(self):
        self.assertEqual(shown("[2] then [2] and [2]"), [(2, "data/b.docx")])

    def test_no_citations_falls_back_to_all(self):
        self.assertEqual(shown("An answer with no citations."), [(1, "data/a.docx"), (2, "data/b.docx"), (3, "data/c.pdf")])

    def test_out_of_range_numbers_ignored(self):
        self.assertEqual(shown("x [2] y [9] z [0]"), [(2, "data/b.docx")])
        # only invalid numbers -> nothing valid cited -> fall back to all
        self.assertEqual(len(shown("x [7]")), 3)

    def test_years_in_brackets_are_not_confused_with_text(self):
        # numbers out of range (like a year) are ignored rather than crashing
        self.assertEqual(shown("In [202] BC Rome won [1]."), [(1, "data/a.docx")])

    def test_no_sources(self):
        self.assertEqual(cited_sources("anything [1]", []), [])


class EndpointCitationTests(unittest.TestCase):
    ANSWER = "Scipio beat Hannibal at Zama [1], ending the war [1]."

    def setUp(self):
        fake_client = mock.MagicMock()
        usage = SimpleNamespace(input_tokens=100, output_tokens=10, cache_read_input_tokens=None, cache_creation_input_tokens=None)
        fake_client.messages.create.return_value = SimpleNamespace(content=[SimpleNamespace(text=self.ANSWER)], usage=usage)
        stream_ctx = fake_client.messages.stream.return_value.__enter__.return_value
        stream_ctx.text_stream = iter(["Scipio beat Hannibal at Zama [1], ", "ending the war [1]."])
        stream_ctx.get_final_message.return_value = SimpleNamespace(usage=usage)
        patches = [
            mock.patch.object(app_module, "rate_limiter", RateLimiter(per_ip_hour=100, global_day=100)),
            mock.patch.object(app_module, "anthropic_client", fake_client),
            mock.patch.object(app_module, "prepare", return_value=([], SOURCES, "system", [], 1.0)),
            mock.patch.object(app_module.metrics, "log_question_metrics"),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.client = TestClient(app_module.app)

    def test_query_returns_only_cited(self):
        body = self.client.post("/query", json={"question": "How did Rome beat Hannibal?"}).json()
        self.assertEqual(body["sources"], SOURCES)  # unchanged, all retrieved files
        self.assertEqual(body["cited_sources"], [{"number": 1, "source": "data/a.docx"}])

    def test_stream_done_event_has_only_cited(self):
        text = self.client.post("/stream", json={"question": "How did Rome beat Hannibal?"}).text
        events = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]
        done = events[-1]
        self.assertEqual(done["type"], "done")
        self.assertEqual(done["sources"], SOURCES)
        self.assertEqual(done["cited_sources"], [{"number": 1, "source": "data/a.docx"}])


if __name__ == "__main__":
    unittest.main()
