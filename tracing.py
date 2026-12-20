"""Sentry Agent Tracing for Soma Physics.

Tracing is off unless SENTRY_DSN or SOMA_TRACE_FILE is set, so the tutor still
works offline with nothing leaving the laptop. Turn it on for development, not
in a classroom: learners' questions and the tutor's answers are sent to Sentry.

What never leaves: the copyrighted syllabus text (only topic, page and match
score are recorded), photos, voice recordings, HTTP bodies, learners' IP
addresses and browser details, and local variables from error reports.

One question looks like this, following Sentry's naming:

    invoke_agent Soma Physics
    ├── search syllabus              topic, page, score
    │   └── embeddings embeddinggemma
    ├── chat gemma4:e4b              soma.step = solve
    ├── execute_tool calculate
    ├── chat gemma4:e4b              soma.step = answer
    └── chat gemma4:e4b              soma.step = self-check
"""

import json
import os
import re
import threading
from contextlib import contextmanager

import sentry_sdk
import sentry_sdk.ai
from dotenv import load_dotenv

from config import BASE_DIR
from prompts import FEW_SHOT

AGENT = "Soma Physics"
PROVIDERS = {"local": "ollama", "gemma_api": "gcp.gemini"}

# The passages end where Soma's next label begins: the question, a follow-up's
# earlier question, or an activity's topic. Keep every label here in step with tutor.py.
_CONTEXT = re.compile(
    r"(SYLLABUS CONTEXT:\n)(.*?)(\n\n(?:EARLIER QUESTION IN THIS CHAT: |QUESTION[ :(]|TOPIC: ))", re.S
)
_CONVERSATION_ID = re.compile(r"[A-Za-z0-9_-]{8,64}")
_file_lock = threading.Lock()

# Words in text that may be JSON, where a line break is written as \n.
_WORD = re.compile(r"\\(?:u[0-9a-fA-F]{4}|.)|([^\W_]+)")
_QUOTE_WORDS = 8
_quotes = set()


# Setup


def options() -> dict:
    """Sentry settings. Kept separate so the tests check the real ones."""
    from sentry_sdk.integrations.argv import ArgvIntegration
    from sentry_sdk.integrations.google_genai import GoogleGenAIIntegration
    from sentry_sdk.integrations.httpx import HttpxIntegration
    from sentry_sdk.integrations.httpx2 import Httpx2Integration

    return {
        "environment": os.environ.get("SENTRY_ENVIRONMENT", "development"),
        "traces_sample_rate": 1.0,
        "before_send_span": _last_step,
        "server_name": "soma-laptop",  # not the real host name
        "trace_propagation_targets": [],
        # Model calls are traced by hand below. Leaving these on would record
        # every call a second time, and each request to Ollama as an HTTP span.
        # Argv would add the command line to error reports.
        "disabled_integrations": [
            ArgvIntegration(), GoogleGenAIIntegration(), HttpxIntegration(), Httpx2Integration(),
        ],
        "data_collection": {
            "user_info": False,
            "cookies": {"mode": "off"},
            "http_headers": {"request": {"mode": "off"}},
            "http_bodies": [],
            "url_query_params": {"mode": "off"},
            "stack_frame_variables": False,
        },
    }


def start() -> bool:
    """Turn tracing on if it is configured. Returns whether it is on."""
    load_dotenv(BASE_DIR / ".env")
    if not (os.environ.get("SENTRY_DSN") or os.environ.get("SOMA_TRACE_FILE")):
        return False
    sentry_sdk.init(**options())
    return True


def _last_step(span, hint):
    """Drop the learner's browser details and this laptop's folder names, then
    keep a local copy of the span exactly as Sentry receives it."""
    attributes = span["attributes"]
    for private in ("user_agent.original", "process.command_args"):
        attributes.pop(private, None)
    for key, value in attributes.items():
        if isinstance(value, str):
            attributes[key] = without_quotes(value)
    path = os.environ.get("SOMA_TRACE_FILE")
    if path:
        # An error here must not escape: the SDK would then send the span as it
        # was before the clean-up above.
        try:
            with _file_lock, open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(span, ensure_ascii=False, default=str) + "\n")
        except OSError as err:
            print("Could not save the trace locally:", err)
    return span


def conversation(conversation_id) -> None:
    """Group this request with the others from the same chat."""
    if conversation_id and _CONVERSATION_ID.fullmatch(str(conversation_id)):
        sentry_sdk.ai.set_conversation_id(str(conversation_id))


# Spans


@contextmanager
def _span(name, **attributes):
    attributes = {k.replace("__", "."): v for k, v in attributes.items() if v is not None}
    with sentry_sdk.start_span(name=name, attributes=attributes) as span:
        try:
            yield span
        except Exception as exc:
            _fail(span, type(exc).__name__, str(exc))
            raise


def _fail(span, error_type, message):
    span.status = "error"
    span.set_attribute("error.type", error_type)
    span.set_attribute("sentry.status.message", message[:200])


def _set(span, values):
    span.set_attributes({k: v for k, v in values.items() if v is not None})


@contextmanager
def agent_run(question, provider, mode="question", history=None):
    """One learner question, or one activity request, from start to finish."""
    with _span(
        f"invoke_agent {AGENT}",
        sentry__op="gen_ai.invoke_agent",
        gen_ai__operation__name="invoke_agent",
        gen_ai__agent__name=AGENT,
        gen_ai__provider__name=PROVIDERS.get(provider, provider),
        gen_ai__input__messages=_json([_message("user", question)]),
        soma__mode=mode,
        soma__history_messages=len(history or []),
    ) as span:
        yield span


def record_answer(span, data) -> None:
    """Record what the learner was shown, and what the self-check concluded."""
    unreadable = span.get_attributes().get("soma.unreadable_steps", [])
    if "check" not in data:
        verdict = "skipped"
    elif "self-check" in unreadable:
        verdict = "unreadable"
    else:
        verdict = "passed" if data["check"].get("ok") else "failed"
    shown = "\n".join(filter(None, [data.get("answer", ""), *data.get("worked_steps", [])]))
    _set(span, {
        "gen_ai.output.messages": _json([_message("assistant", shown)]),
        "soma.hint": data.get("hint"),
        "soma.citation": data.get("citation"),
        "soma.found_in_syllabus": bool(data.get("sources")),
        "soma.model_says_in_syllabus": data.get("in_syllabus"),
        "soma.calculator_calls": len(data.get("calculated", [])),
        "soma.self_check": verdict,
        "soma.self_check_problem": (data.get("check") or {}).get("problem") or None,
    })


def note(key, value) -> None:
    """Add a detail to the current agent run."""
    span = sentry_sdk.get_current_span()
    if span is not None:
        span.set_attribute(key, value)


def unreadable(step) -> None:
    """Note that the model's reply to this step was not valid JSON."""
    span = sentry_sdk.get_current_span()
    if span is not None:
        seen = span.get_attributes().get("soma.unreadable_steps", [])
        span.set_attribute("soma.unreadable_steps", [*seen, step])


@contextmanager
def syllabus_search(query, threshold):
    with _span(
        "search syllabus",
        sentry__op="function",
        soma__search__query=query,
        soma__search__threshold=threshold,
    ) as span:
        yield span


def record_search(span, chunks, best, in_syllabus) -> None:
    _set(span, {
        "soma.search.best_score": round(best, 3),
        "soma.search.in_syllabus": bool(in_syllabus),
        "soma.search.topics": [c["topic"] for c in chunks],
        "soma.search.pages": [c["page"] for c in chunks],
        "soma.search.characters": sum(len(c["text"]) for c in chunks),
    })


def traced_embed(send, *, model, **kwargs):
    with _span(
        f"embeddings {model}",
        sentry__op="gen_ai.embeddings",
        gen_ai__operation__name="embeddings",
        gen_ai__agent__name=AGENT,
        gen_ai__provider__name="ollama",
        gen_ai__request__model=model,
    ) as span:
        response = send(model=model, **kwargs)
        _record_usage(span, response, model)
        return response


def traced_tool(name, arguments, run):
    """Run a tool. Soma's calculator returns its errors as text, so without the
    check here a failed calculation would look like a successful call."""
    with _span(
        f"execute_tool {name}",
        sentry__op="gen_ai.execute_tool",
        gen_ai__operation__name="execute_tool",
        gen_ai__agent__name=AGENT,
        gen_ai__tool__name=name,
        gen_ai__tool__call__arguments=_json(dict(arguments)),
    ) as span:
        result = run()
        span.set_attribute("gen_ai.tool.call.result", result)
        if result.startswith("error:"):
            _fail(span, "ToolError", result)
        return result


def traced_chat(send, *, provider, model, step=None, **kwargs):
    """One request to the model."""
    messages = kwargs.get("messages", [])
    settings = kwargs.get("options") or {}
    with _span(
        f"chat {model}",
        sentry__op="gen_ai.chat",
        gen_ai__operation__name="chat",
        gen_ai__agent__name=AGENT,
        gen_ai__provider__name=PROVIDERS.get(provider, provider),
        gen_ai__request__model=model,
        gen_ai__request__temperature=settings.get("temperature"),
        gen_ai__request__top_p=settings.get("top_p"),
        gen_ai__request__top_k=settings.get("top_k"),
        gen_ai__request__max_tokens=settings.get("num_predict"),
        gen_ai__system_instructions="\n\n".join(m["content"] for m in messages if m["role"] == "system") or None,
        gen_ai__input__messages=_json(_readable_messages(messages)),
        gen_ai__tool__definitions=_tool_definitions(kwargs.get("tools")),
        soma__step=step,
        soma__thinking=kwargs.get("think"),
        soma__few_shot_messages=sum(m in FEW_SHOT for m in messages),
        soma__context_window=settings.get("num_ctx"),
    ) as span:
        response = send(model=model, **kwargs)
        _record_reply(span, response, messages)
        _record_usage(span, response, model)
        return response


# What goes on a span


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _message(role, text) -> dict:
    return {"role": role, "parts": [{"type": "text", "content": text}]}


def without_syllabus(text) -> str:
    """Replace syllabus passages with a note of how long they were."""

    def note(match):
        passages = match[2]
        if passages.startswith("NO MATCHING SYLLABUS CONTENT"):
            return match[0]
        return f"{match[1]}[{len(passages)} characters of syllabus text not recorded]{match[3]}"

    return _CONTEXT.sub(note, text)


def protect(chunks) -> None:
    """Remember the syllabus wording, so quotes of it can be removed even when
    the model repeats them in its own reply. Topic headings are not protected."""
    for chunk in chunks:
        heading = " ".join(_words(chunk["topic"]))
        words = _words(chunk["text"])
        for i in range(len(words) - _QUOTE_WORDS + 1):
            run = " ".join(words[i : i + _QUOTE_WORDS])
            if run not in heading:
                _quotes.add(run)


def _words(text) -> list:
    return [m[1].lower() for m in _WORD.finditer(text) if m[1]]


def without_quotes(text) -> str:
    """Remove any run of 8 or more words copied from the syllabus."""
    words = [m for m in _WORD.finditer(text) if m[1]]
    quoted = [False] * len(words)
    for i in range(len(words) - _QUOTE_WORDS + 1):
        if " ".join(m[1].lower() for m in words[i : i + _QUOTE_WORDS]) in _quotes:
            quoted[i : i + _QUOTE_WORDS] = [True] * _QUOTE_WORDS
    out, end = [], 0
    for i, m in enumerate(words):
        if quoted[i] and not (i and quoted[i - 1]):
            out += [text[end : m.start()], "[syllabus quote removed]"]
        if quoted[i]:
            end = m.end()
    return "".join(out) + text[end:]


def _tool_call_parts(calls, start) -> list:
    return [
        {"type": "tool_call", "id": f"call_{start + i}", "name": c.function.name,
         "arguments": dict(c.function.arguments or {})}
        for i, c in enumerate(calls)
    ]


def _readable_messages(messages) -> list:
    """The conversation in Sentry's format. System text has its own attribute,
    and the two fixed example answers are only counted."""
    out, asked, answered = [], 0, 0
    for m in messages:
        if m["role"] == "system" or m in FEW_SHOT:
            continue
        if m["role"] == "tool":
            out.append({"role": "tool", "parts": [{
                "type": "tool_call_response", "id": f"call_{answered}",
                "name": m.get("tool_name"), "content": m["content"],
            }]})
            answered += 1
            continue
        parts = [{"type": "text", "content": without_syllabus(m["content"])}] if m.get("content") else []
        if m.get("images"):
            parts.append({"type": "text", "content": f"[{len(m['images'])} photo or recording not recorded]"})
        calls = m.get("tool_calls") or []
        parts += _tool_call_parts(calls, asked)
        asked += len(calls)
        out.append({"role": m["role"], "parts": parts})
    return out


def _tool_definitions(tools):
    if not tools:
        return None
    return _json([{"name": t.__name__, "description": (t.__doc__ or "").strip()} for t in tools])


def _record_reply(span, response, messages) -> None:
    message = response.message
    calls = message.tool_calls or []
    asked = sum(len(m.get("tool_calls") or []) for m in messages)
    parts = [{"type": "text", "content": message.content}] if message.content else []
    parts += _tool_call_parts(calls, asked)
    reason = getattr(response, "done_reason", None)
    _set(span, {
        "gen_ai.output.messages": _json([{"role": "assistant", "parts": parts}]),
        "gen_ai.response.finish_reasons": _json([reason]) if reason else None,
        # Only the length: the model's reasoning can quote the syllabus.
        "soma.thinking_characters": len(getattr(message, "thinking", None) or ""),
    })


def _record_usage(span, response, model) -> None:
    used_in = getattr(response, "prompt_eval_count", None)
    used_out = getattr(response, "eval_count", None)
    total = (used_in or 0) + (used_out or 0)
    _set(span, {
        "gen_ai.response.model": getattr(response, "model", None) or model,
        "gen_ai.usage.input_tokens": used_in,
        "gen_ai.usage.output_tokens": used_out,
        "gen_ai.usage.reasoning.output_tokens": getattr(response, "reasoning_count", None),
        "gen_ai.usage.total_tokens": total or None,
    })
    # Ollama reports where the time went, in nanoseconds.
    for field, name in (
        ("load_duration", "soma.seconds.load_model"),
        ("prompt_eval_duration", "soma.seconds.read_prompt"),
        ("eval_duration", "soma.seconds.write_reply"),
    ):
        value = getattr(response, field, None)
        if value is not None:
            span.set_attribute(name, round(value / 1e9, 3))
