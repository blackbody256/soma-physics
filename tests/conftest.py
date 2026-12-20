"""A tiny made-up syllabus and a fake model, so tests need no Ollama or database."""

import json
import sqlite3
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import sentry_sdk
from sentry_sdk.transport import Transport

import config

PASSAGES = [
    "Zebra-marked passage one: learners relate force and area to pressure in solids.",
    "Zebra-marked passage two: learners investigate pressure in liquids using a holed tin.",
]


def _build_database(path):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, source, page, topic, subtopic, text, embedding)")
    conn.execute("CREATE VIRTUAL TABLE chunks_fts USING fts5(text)")
    for i, text in enumerate(PASSAGES, 1):
        vector = np.array([1.0, 0.0], dtype=np.float32).tobytes()
        conn.execute("INSERT INTO chunks VALUES (?,?,?,?,?,?,?)", (i, "test", 30 + i, "Pressure", "", text, vector))
        conn.execute("INSERT INTO chunks_fts (rowid, text) VALUES (?,?)", (i, text))
    conn.commit()
    conn.close()


# tutor.py opens the database on import, so point it at the test one first.
config.DB_PATH = Path(tempfile.mkdtemp()) / "test.db"
_build_database(config.DB_PATH)

import model_router  # noqa: E402
import retrieve  # noqa: E402
import tracing  # noqa: E402

ANSWER = {
    "in_syllabus": True, "hint": "Which formula?", "answer": "The pressure is 2000 Pa.",
    "worked_steps": ["600 N / 0.3 m2 = 2000 Pa"], "citation": "Pressure", "check_question": "And on 0.6 m2?",
}
CHECK_OK = {"ok": True, "problem": "", "corrected_answer": ""}


def reply(content="", calls=(), tokens=(100, 20)):
    if not isinstance(content, str):
        content = json.dumps(content)
    tool_calls = [SimpleNamespace(function=SimpleNamespace(name=n, arguments=a)) for n, a in calls]
    return SimpleNamespace(
        model="gemma4:e4b", done_reason="stop", prompt_eval_count=tokens[0], eval_count=tokens[1],
        load_duration=0, prompt_eval_duration=1_000_000_000, eval_duration=2_000_000_000,
        message=SimpleNamespace(content=content, thinking="", tool_calls=tool_calls or None),
    )


class FakeModel:
    """Gives the queued replies in order. An exception in the queue is raised."""

    def __init__(self):
        self.replies, self.similarity = [], 1.0

    def chat(self, **kwargs):
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def embed(self, **kwargs):
        s = self.similarity
        return SimpleNamespace(model="embeddinggemma", prompt_eval_count=9, embeddings=[[s, (1 - s * s) ** 0.5]])


class Outbox(Transport):
    """Keeps everything the SDK would have sent to Sentry."""

    def __init__(self):
        super().__init__()
        self.envelopes = []

    def capture_envelope(self, envelope):
        self.envelopes.append(envelope)

    def flush(self, *args, **kwargs):
        pass

    def kill(self):
        pass

    def raw(self):
        sentry_sdk.flush()
        return b"\n".join(e.serialize() for e in self.envelopes).decode("utf-8", "replace")

    def spans(self):
        sentry_sdk.flush()
        found = []
        for envelope in self.envelopes:
            for item in envelope.items:
                if item.type == "span":
                    found += json.loads(item.get_bytes())["items"]
        for s in found:
            s["attributes"] = {k: v["value"] for k, v in s["attributes"].items()}
        return sorted(found, key=lambda s: s["start_timestamp"])


@pytest.fixture
def model(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(model_router, "_ollama", fake)
    monkeypatch.setattr(retrieve, "client", fake)
    return fake


@pytest.fixture
def outbox():
    box = Outbox()
    sentry_sdk.init(dsn="https://public@example.invalid/1", transport=box, **tracing.options())
    yield box
    sentry_sdk.get_client().close()
    sentry_sdk.get_global_scope().set_client(None)
