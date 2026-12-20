"""One test per fix, using the fake model (no Ollama needed)."""

import json

from conftest import ANSWER, CHECK_OK, reply
from test_tracing import CALCULATION, QUESTION, named

EXPLAINED = {**ANSWER, "worked_steps": []}  # no steps, so no self-check
HISTORY = [{"role": "user", "content": QUESTION}, {"role": "assistant", "content": "The pressure is 2000 Pa."}]


def inputs(spans, step):
    """What the model was sent at this step, as text."""
    return [json.dumps(s["attributes"]["gen_ai.input.messages"]) for s in spans if s["attributes"].get("soma.step") == step]


def test_fix1_a_weak_match_goes_to_gemma_to_decide(model, outbox):
    from tutor import tutor_answer

    model.similarity = 0.25  # below the old cut-off of 0.35
    model.replies = [reply(EXPLAINED)]
    tutor_answer("Why does a tractor need wide tyres?")
    sent = inputs(outbox.spans(), "answer")[0]

    assert "characters of syllabus text not recorded" in sent
    assert "NO MATCHING" not in sent


def test_fix1_an_unrelated_question_is_still_refused_at_once(model, outbox):
    from tutor import tutor_answer

    model.similarity = 0.08
    model.replies = [reply({**EXPLAINED, "in_syllabus": False})]
    tutor_answer("Who won the World Cup in 2018?")

    assert "NO MATCHING" in inputs(outbox.spans(), "answer")[0]


def test_fix2_a_follow_up_is_searched_with_the_earlier_question(model, outbox):
    from tutor import tutor_answer

    model.replies = [reply(EXPLAINED)]
    tutor_answer("Why?", HISTORY)
    queries = [s["attributes"]["soma.search.query"] for s in named(outbox.spans(), "search syllabus")]

    assert queries == ["Why?", f"{QUESTION} Why?"]


def test_fix3_examples_only_name_real_topics():
    from prompts import FEW_SHOT, SYSTEM_PROMPT

    text = SYSTEM_PROMPT + json.dumps(FEW_SHOT)
    for invented in ("Thermal Physics", "Forces and their Effects", "Transfer of Heat Energy"):
        assert invented not in text


def test_fix4_a_repeated_sum_runs_once_and_ends_the_loop(model, outbox):
    from tutor import tutor_answer

    same = [("calculate", {"expression": "600 / 0.3"})]
    model.replies = [reply(calls=same), reply(calls=same), reply(ANSWER), reply(CHECK_OK)]
    data = tutor_answer(QUESTION)
    spans = outbox.spans()

    assert len(named(spans, "execute_tool")) == 1
    assert data["calculated"] == ["600 / 0.3 = 2000"]
    assert len(inputs(spans, "solve")) == 2  # not five
    assert named(spans, "invoke_agent")[0]["attributes"]["soma.solve.stopped_repeating"] is True


def test_fix5_the_calculation_step_sees_the_chat(model, outbox):
    from tutor import tutor_answer

    model.replies = list(CALCULATION)
    tutor_answer("You said 3000 Pa, right?", HISTORY)

    assert "The pressure is 2000 Pa." in inputs(outbox.spans(), "solve")[0]


def test_fix6_the_self_check_is_told_the_earlier_question(model, outbox):
    from tutor import tutor_answer

    model.replies = list(CALCULATION)
    tutor_answer("What if it stood on 0.2 m2 instead?", HISTORY)

    assert "EARLIER QUESTION: A box weighs 600 N" in inputs(outbox.spans(), "self-check")[0]


def test_fix6_the_prompts_forbid_invented_numbers():
    from prompts import CHECK_PROMPT, SOLVER_PROMPT, SYSTEM_PROMPT

    assert "do not guess" in SOLVER_PROMPT
    assert "never gave" in CHECK_PROMPT
    assert "Never\n  invent a value" in SYSTEM_PROMPT


def test_fix2_gemma_is_told_the_question_is_a_follow_up(model, outbox):
    from tutor import tutor_answer

    model.replies = [reply(EXPLAINED)]
    tutor_answer("Why?", HISTORY)
    sent = inputs(outbox.spans(), "answer")[0]

    assert "EARLIER QUESTION IN THIS CHAT: A box weighs 600 N" in sent
    assert "a follow-up to the earlier question" in sent


def test_a_follow_up_still_hides_the_syllabus(model, outbox):
    """Fix 2 changed the wording around the question. The first privacy layer
    must still replace the passages with a note of their length."""
    from conftest import PASSAGES
    from tutor import tutor_answer

    model.replies = [reply(EXPLAINED)]
    tutor_answer("Why?", HISTORY)
    sent = inputs(outbox.spans(), "answer")[0]

    assert "characters of syllabus text not recorded" in sent
    assert "EARLIER QUESTION IN THIS CHAT: A box weighs 600 N" in sent  # the question stays readable
    assert "[syllabus quote removed]" not in sent  # the backup layer had nothing left to do
    for passage in PASSAGES:
        assert passage[:20] not in sent
