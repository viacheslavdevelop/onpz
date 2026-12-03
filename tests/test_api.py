"""Tests for FastAPI endpoints using TestClient and a stub RAGService."""

import unittest
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from onpz_rag.api import create_app
from onpz_rag.domain.models import (
    LLMStatus,
    RAGAnswer,
    RetrievalResult,
    SearchHit,
    SourceCard,
    TokenUsage,
)


class FastAPITest(unittest.TestCase):
    def setUp(self) -> None:
        self.source = SourceCard(
            number=1,
            chunk_id="c1",
            score=0.95,
            document="doc.md",
            section="Sec",
            subsection=None,
            type="text",
            text="Давление 0,45 МПа.",
        )
        self.svc = MagicMock()
        self.svc.retriever.chunk_lookup = {"c1": object()}
        self.svc.llm_client.probe.return_value = LLMStatus(ok=True, model="t-lite")
        self.svc.retrieve.return_value = RetrievalResult(
            question="Давление?",
            search_query="Давление?",
            hits=[SearchHit("c1", 0.95)],
            sources=[self.source],
            context="[1] chunk_id=c1\nДавление 0,45 МПа.",
            context_truncated=False,
            omitted_sources=0,
            latency_s=0.05,
        )
        self.svc.ask.return_value = RAGAnswer(
            question="Давление?",
            answer="Давление 0,45 МПа [1].",
            refused=False,
            sources=[self.source],
            context="[1] chunk_id=c1\nДавление 0,45 МПа.",
            context_truncated=False,
            omitted_sources=0,
            latency_s=0.5,
            retrieval_latency_s=0.05,
            generation_latency_s=0.45,
            usage=TokenUsage(10, 5),
            settings={"top_k": 5},
        )
        self.client = TestClient(create_app(service=self.svc))

    def test_health(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["chunks_loaded"], 1)
        self.assertTrue(data["llm"]["ok"])

    def test_retrieve_and_ask(self) -> None:
        ret = self.client.post("/v1/retrieve", json={"question": "Давление?"})
        self.assertEqual(ret.status_code, 200)
        self.assertEqual(ret.json()["sources"][0]["chunk_id"], "c1")

        ask = self.client.post("/v1/ask", json={"question": "Давление?"})
        self.assertEqual(ask.status_code, 200)
        self.assertEqual(ask.json()["answer"], "Давление 0,45 МПа [1].")

    def test_ask_stream_emits_sse_events(self) -> None:
        view = self.svc.retrieve.return_value
        self.svc.ask_stream.return_value = (view, iter(["Давление ", "0,45 МПа [1]."]))
        resp = self.client.post("/v1/ask/stream", json={"question": "Давление?"})
        self.assertEqual(resp.status_code, 200)
        body = resp.text
        self.assertIn("event: sources", body)
        self.assertIn("event: token", body)
        self.assertIn("event: done", body)


if __name__ == "__main__":
    unittest.main()
