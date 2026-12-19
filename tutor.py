import json
import re

import ollama

import tracing
from config import (
    CALC_OPTIONS,
    CHAT_MODEL,
    KEEP_ALIVE,
    OPTIONS,
    SELF_CHECK,
    STRICT_OPTIONS,
    USE_THINKING,
)
from prompts import (
    ACTIVITY_PROMPT,
    ACTIVITY_SCHEMA,
    ANSWER_SCHEMA,
    CHECK_PROMPT,
    CHECK_SCHEMA,
    FEW_SHOT,
    SOLVER_PROMPT,
    SYSTEM_PROMPT,
)
from retrieve import Index
from model_router import GEMMA_API, LOCAL, chat as route_chat
from tools import calculate

index = Index()

NO_CONTEXT = "NO MATCHING SYLLABUS CONTENT. Tell the learner kindly that this is outside the syllabus."


def chat(provider=LOCAL, **kwargs):
    kwargs.setdefault("model", CHAT_MODEL)
    kwargs.setdefault("keep_alive", KEEP_ALIVE)
    if provider == GEMMA_API:
        return route_chat(provider=provider, **kwargs)
    try:
        return route_chat(provider=provider, **kwargs)
    except ollama.ResponseError as err:
        if kwargs.get("think") and "think" in str(err).lower():
            kwargs.pop("think", None)
            return route_chat(provider=provider, **kwargs)
        raise


def parse_json(text, fallback, step):
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        tracing.unreadable(step)
        return {**fallback, "answer": text or ""}


def format_context(chunks):
    blocks = []
    for c in chunks:
        label = c["topic"] + (f", {c['subtopic']}" if c["subtopic"] else "")
        blocks.append(f"[{label}]\n{c['text']}")
    return "\n\n".join(blocks)


def is_calculation(question: str) -> bool:
    return bool(re.search(r"\d", question))


def solve_with_tools(question, context, provider=LOCAL, past=()):
    messages = [
        {"role": "system", "content": SOLVER_PROMPT},
        *past,
        {"role": "user", "content": f"SYLLABUS CONTEXT:\n{context}\n\nQUESTION: {question}"},
    ]
    done = {}  # expression -> result, so a repeated sum is not run or listed twice
    for _ in range(5):
        msg = chat(provider=provider, step="solve", messages=messages, tools=[calculate], think=USE_THINKING, options=CALC_OPTIONS).message
        if not msg.tool_calls:
            return msg.content or "", [f"{e} = {r}" for e, r in done.items()]
        messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": msg.tool_calls})
        new = False
        for call in msg.tool_calls:
            args = call.function.arguments or {}
            expr = str(args.get("expression", ""))
            if call.function.name == "calculate" and expr in done:
                out = done[expr]
            else:
                new = True
                out = tracing.traced_tool(
                    call.function.name,
                    args,
                    lambda: calculate(expr) if call.function.name == "calculate" else "error: unknown tool",
                )
                if call.function.name == "calculate":
                    done[expr] = out
            messages.append({"role": "tool", "content": out, "tool_name": call.function.name})
        if not new:
            tracing.note("soma.solve.stopped_repeating", True)
            break  # only repeats: asking again would not add anything
    return "", [f"{e} = {r}" for e, r in done.items()]


def self_check(question, data, provider=LOCAL, earlier=""):
    steps = "\n".join(data.get("worked_steps", []))
    calc = "\n".join(data.get("calculated", [])) or "none"
    if earlier:
        question = f"{question}\n\nEARLIER QUESTION: {earlier}"
    resp = chat(
        provider=provider,
        step="self-check",
        messages=[
            {"role": "system", "content": CHECK_PROMPT},
            {"role": "user", "content": f"QUESTION: {question}\n\nWORKED STEPS:\n{steps}\n\nCALCULATOR RESULTS:\n{calc}"},
        ],
        format=CHECK_SCHEMA,
        options=STRICT_OPTIONS,
    )
    return parse_json(resp.message.content, {"ok": True, "problem": "", "corrected_answer": ""}, "self-check")


def tutor_answer(question: str, history=None, provider=LOCAL) -> dict:
    with tracing.agent_run(question, provider, history=history) as span:
        data = _tutor_answer(question, history, provider)
        tracing.record_answer(span, data)
        return data


def earlier_question(history):
    """The learner's previous question in this chat, if any."""
    asked = [str(m.get("content", "")) for m in (history or []) if m.get("role") == "user"]
    return asked[-1][:500] if asked else ""


def search(question, earlier):
    """Search with the question alone and, in a chat, with the earlier question too,
    so that "Why?" is searched as a follow-up. Keep the better match."""
    found = index.search(question)
    if earlier:
        follow_up = index.search(f"{earlier} {question}")
        if follow_up[1] > found[1]:
            found = follow_up
    return found


def _tutor_answer(question, history, provider) -> dict:
    past = [
        {"role": m["role"], "content": str(m.get("content", ""))[:1500]}
        for m in (history or [])
        if m.get("role") in ("user", "assistant")
    ][-8:]
    earlier = earlier_question(history)
    chunks, best, in_syllabus = search(question, earlier)
    context = format_context(chunks) if in_syllabus else NO_CONTEXT

    draft, calc = "", []
    if in_syllabus and is_calculation(question):
        draft, calc = solve_with_tools(question, context, provider, past)

    user = f"SYLLABUS CONTEXT:\n{context}\n\nQUESTION: {question}"
    if earlier:
        # Without this, Gemma answers "Why?" as if it were a whole question.
        user = (f"SYLLABUS CONTEXT:\n{context}\n\nEARLIER QUESTION IN THIS CHAT: {earlier}\n\n"
                f"QUESTION (a follow-up to the earlier question, answer it as one): {question}")
    if calc:
        user += "\n\nCALCULATOR RESULTS (use exactly):\n" + "\n".join(calc)
    if draft:
        user += f"\n\nDRAFT SOLUTION:\n{draft}"

    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *FEW_SHOT, *past, {"role": "user", "content": user}]
    resp = chat(provider=provider, step="answer", messages=messages, format=ANSWER_SCHEMA, options=OPTIONS)
    data = parse_json(resp.message.content, {"in_syllabus": in_syllabus, "hint": "", "worked_steps": [], "citation": "", "check_question": ""}, "answer")
    data["calculated"] = calc
    data["retrieval_score"] = round(best, 3)
    data["sources"] = ([{ "topic": c["topic"], "subtopic": c["subtopic"], "page": c["page"] } for c in chunks] if in_syllabus else [])
    if SELF_CHECK and data.get("worked_steps"):
        data["check"] = self_check(question, data, provider, earlier)
    return data


def make_activity(topic: str, provider=LOCAL) -> dict:
    with tracing.agent_run(topic, provider, mode="activity"):
        return _make_activity(topic, provider)


def _make_activity(topic, provider) -> dict:
    chunks, _, in_syllabus = index.search(topic, k=3)
    context = format_context(chunks) if in_syllabus else NO_CONTEXT
    resp = chat(
        provider=provider,
        step="activity",
        messages=[
            {"role": "system", "content": ACTIVITY_PROMPT},
            {"role": "user", "content": f"SYLLABUS CONTEXT:\n{context}\n\nTOPIC: {topic}"},
        ],
        format=ACTIVITY_SCHEMA,
        options=OPTIONS,
    )
    return parse_json(
        resp.message.content,
        {"title": "Activity of integration", "scenario": "", "task": "", "materials": [], "guiding_steps": [], "success_criteria": [], "citation": ""},
        "activity",
    )


def warm_up():
    chat(provider=LOCAL, step="warm-up", messages=[{"role": "user", "content": "Reply with the word ready."}], options={"num_predict": 5})
