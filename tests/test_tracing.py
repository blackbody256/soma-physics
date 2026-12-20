import json
import socket

import pytest
from fastapi.testclient import TestClient

import tracing
from conftest import ANSWER, CHECK_OK, PASSAGES, reply

QUESTION = "A box weighs 600 N and rests on 0.3 m2. What pressure does it exert?"
CALCULATION = [
    reply(calls=[("calculate", {"expression": "600 / 0.3"})]),
    reply("The pressure is 2000 Pa."),
    reply(ANSWER, tokens=(900, 150)),
    reply(CHECK_OK),
]


@pytest.fixture
def client(model):
    import app

    return TestClient(app.app, raise_server_exceptions=False)  # no lifespan, so no warm-up call


def named(spans, start):
    return [s for s in spans if s["name"].startswith(start)]


def test_one_question_makes_one_agent_run(model, outbox):
    from tutor import tutor_answer

    model.replies = list(CALCULATION)
    data = tutor_answer(QUESTION)
    spans = outbox.spans()
    run = named(spans, "invoke_agent")[0]
    children = [s for s in spans if s.get("parent_span_id") == run["span_id"]]

    assert data["answer"] == ANSWER["answer"]
    assert [(s["name"], s["attributes"].get("soma.step")) for s in children] == [
        ("search syllabus", None),
        ("chat gemma4:e4b", "solve"),
        ("execute_tool calculate", None),
        ("chat gemma4:e4b", "solve"),
        ("chat gemma4:e4b", "answer"),
        ("chat gemma4:e4b", "self-check"),
    ]
    assert run["attributes"]["soma.self_check"] == "passed"
    assert run["attributes"]["soma.calculator_calls"] == 1


def test_tokens_and_tool_calls_are_recorded(model, outbox):
    from tutor import tutor_answer

    model.replies = list(CALCULATION)
    tutor_answer(QUESTION)
    spans = outbox.spans()
    answer = next(s["attributes"] for s in spans if s["attributes"].get("soma.step") == "answer")
    tool = named(spans, "execute_tool")[0]["attributes"]
    second_solve = [s["attributes"] for s in spans if s["attributes"].get("soma.step") == "solve"][1]
    parts = [p for m in json.loads(second_solve["gen_ai.input.messages"]) for p in m["parts"]]

    assert (answer["gen_ai.usage.input_tokens"], answer["gen_ai.usage.output_tokens"]) == (900, 150)
    assert answer["gen_ai.usage.total_tokens"] == 1050
    assert json.loads(tool["gen_ai.tool.call.arguments"]) == {"expression": "600 / 0.3"}
    assert tool["gen_ai.tool.call.result"] == "2000"
    assert [p["id"] for p in parts if p["type"].startswith("tool_call")] == ["call_0", "call_0"]


def test_failed_calculation_is_marked_but_the_tutor_carries_on(model, outbox):
    from tutor import tutor_answer

    model.replies = [reply(calls=[("calculate", {"expression": "600 N / 0.3"})]), *CALCULATION[1:]]
    data = tutor_answer(QUESTION)
    tool = named(outbox.spans(), "execute_tool")[0]

    assert tool["status"] == "error"
    assert tool["attributes"]["error.type"] == "ToolError"
    assert data["answer"] == ANSWER["answer"]


def test_unreadable_self_check_is_visible(model, outbox):
    from tutor import tutor_answer

    model.replies = [*CALCULATION[:3], reply("The working looks wrong to me.")]
    data = tutor_answer(QUESTION)
    run = named(outbox.spans(), "invoke_agent")[0]

    assert data["check"]["ok"] is True  # what Soma does today
    assert run["attributes"]["soma.self_check"] == "unreadable"


@pytest.mark.parametrize("crash", [False, True])
def test_private_text_never_leaves(client, model, outbox, crash):
    model.replies = [*CALCULATION[:2], RuntimeError("model crashed")] if crash else list(CALCULATION)
    response = client.post(
        "/api/ask",
        json={"question": QUESTION, "conversation_id": "chat-00000001"},
        headers={"X-Forwarded-For": "10.9.8.7"},
    )
    sent = outbox.raw()

    assert response.status_code == (500 if crash else 200)
    assert "invoke_agent Soma Physics" in sent
    assert ("model crashed" in sent) is crash
    assert "characters of syllabus text not recorded" in sent
    for passage in PASSAGES:
        assert passage not in sent
        assert passage[:30] not in sent
    assert "testclient" not in sent and "10.9.8.7" not in sent  # the learner's browser and address
    assert socket.gethostname() not in "".join(json.dumps(s["attributes"]) for s in outbox.spans())


def test_syllabus_quoted_by_the_model_is_removed(model, outbox):
    from tutor import tutor_answer

    quoting = {**ANSWER, "answer": f'The syllabus says:\n"{PASSAGES[0].upper()}" So 2000 Pa.', "worked_steps": [PASSAGES[1].replace(" ", "\n")]}
    model.replies = [*CALCULATION[:2], reply(quoting), reply(CHECK_OK)]
    data = tutor_answer(QUESTION)
    run = named(outbox.spans(), "invoke_agent")[0]["attributes"]
    sent = " ".join(tracing._words(outbox.raw()))

    assert PASSAGES[0].upper() in data["answer"]  # the learner still sees the whole answer
    for passage in PASSAGES:
        assert " ".join(tracing._words(passage)[:8]) not in sent
    shown = json.loads(run["gen_ai.output.messages"])[0]["parts"][0]["content"]
    assert shown == 'The syllabus says:\n"[syllabus quote removed]." So 2000 Pa.\n[syllabus quote removed].'


def test_a_broken_trace_file_does_not_undo_the_clean_up(client, model, outbox, monkeypatch, tmp_path):
    monkeypatch.setenv("SOMA_TRACE_FILE", str(tmp_path / "missing" / "run.jsonl"))
    model.replies = [*CALCULATION[:2], reply({**ANSWER, "answer": PASSAGES[0]}), reply(CHECK_OK)]
    client.post("/api/ask", json={"question": QUESTION})
    sent = outbox.raw()

    assert "[syllabus quote removed]" in sent
    assert PASSAGES[0] not in sent and "testclient" not in sent


def test_photos_are_not_recorded(model, outbox):
    from media import question_from_image

    model.replies = [reply("What is pressure?")]
    question_from_image(b"private-photo-bytes")
    sent = outbox.raw()

    assert "1 photo or recording not recorded" in sent
    assert "private-photo" not in sent


def test_each_chat_keeps_its_own_conversation(client, model, outbox):
    for chat in ("chat-aaaaaaaa", "chat-bbbbbbbb", None, "bad id!"):
        model.replies = list(CALCULATION)
        client.post("/api/ask", json={"question": QUESTION, "conversation_id": chat})
    runs = named(outbox.spans(), "invoke_agent")

    assert [r["attributes"].get("gen_ai.conversation.id") for r in runs] == ["chat-aaaaaaaa", "chat-bbbbbbbb", None, None]


def test_off_unless_configured(monkeypatch):
    monkeypatch.setattr(tracing, "load_dotenv", lambda path: None)
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    monkeypatch.delenv("SOMA_TRACE_FILE", raising=False)
    assert tracing.start() is False


def test_tutor_works_with_tracing_off(model):
    from tutor import tutor_answer

    model.replies = list(CALCULATION)
    assert tutor_answer(QUESTION)["answer"] == ANSWER["answer"]
