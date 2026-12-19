"""Ask Soma the test questions and record what a learner would see.

    python evals/run.py before            every question and chat, three times
    python evals/run.py before --rounds 1
    python evals/run.py before-edge --file evals/edge_cases.json

Answers go to traces/<name>-answers.jsonl and traces to Sentry, where <name> is
the environment. Stop with Ctrl+C at any time: the same command carries on.
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

UNITS = {
    "Pa": r"pa(?:scals?)?", "W": r"w(?:atts?)?", "J": r"j(?:oules?)?",
    "m": r"m(?:et(?:re|er)s?)?", "cm": r"c(?:enti)?m(?:et(?:re|er)s?)?",
}


def has_number(text, number, unit) -> bool:
    """True if the text gives this number with this unit, in any usual style."""
    text = re.sub(r"\\text|\\mathrm|\\,|[${}*~]", "", text)
    text = re.sub(r"(?<=\d)[, ](?=\d{3}\b)", "", text)
    for found in re.finditer(rf"(\d+(?:\.\d+)?)\s*{UNITS[unit]}\b", text, re.I):
        if abs(float(found[1]) - number) <= 0.01 * number:
            return True
    return False


def outcome(question, data) -> str:
    """correct, refused, not refused, or check (a person decides)."""
    if question.get("judge"):
        return "check"
    refused = data.get("in_syllabus") is False  # the page then warns "outside the syllabus"
    if not question["answer"]:
        return "correct" if refused else "not refused"
    if refused:
        return "refused"
    text = " ".join([data.get("answer", ""), *data.get("worked_steps", [])])
    if "number" in question:
        good = has_number(text, question["number"], question["unit"])
    elif "all" in question:
        good = all(word in text.lower() for word in question["all"])
    else:
        good = any(word in text.lower() for word in question["any"])
    return "correct" if good else "check"


def remembered(data) -> str:
    """What the page keeps from an answer as chat history."""
    return "\n".join(filter(None, [data.get("hint"), data.get("answer"), *data.get("worked_steps", []), data.get("check_question")]))


def plan(rounds, file):
    """Every chat to hold, as (round, name, turns). A single question is a chat of one."""
    test = json.loads((ROOT / file).read_text(encoding="utf-8"))
    for n in range(1, rounds + 1):
        for q in test["questions"]:
            yield n, str(q["id"]), [q]
        for c in test["chats"]:
            yield n, c["id"], c["turns"]


def main():
    args = argparse.ArgumentParser()
    args.add_argument("name")
    args.add_argument("--rounds", type=int, default=3)
    args.add_argument("--only", help="for example 9,17,A")
    args.add_argument("--file", default="evals/questions.json")
    args = args.parse_args()

    (ROOT / "traces").mkdir(exist_ok=True)
    os.environ["SENTRY_ENVIRONMENT"] = args.name
    os.environ["SOMA_TRACE_FILE"] = str(ROOT / "traces" / f"{args.name}-spans.jsonl")
    os.environ["SENTRY_AGENT_HINTS"] = "0"
    saved = ROOT / "traces" / f"{args.name}-answers.jsonl"

    import sentry_sdk

    import tracing
    from tutor import tutor_answer, warm_up

    tracing.start()
    print("Sending traces to Sentry" if os.environ.get("SENTRY_DSN") else "No SENTRY_DSN, so traces are only saved here", f"(environment: {args.name})")

    done = set()
    if saved.exists():
        done = {(r["round"], r["id"]) for r in map(json.loads, saved.open(encoding="utf-8")) if r["last"]}
    wanted = args.only.split(",") if args.only else None
    chats = [c for c in plan(args.rounds, args.file) if not wanted or c[1] in wanted]
    todo = [c for c in chats if c[:2] not in done]
    total, count = sum(len(c[2]) for c in chats), sum(len(c[2]) for c in chats if c[:2] in done)
    if count:
        print(f"Carrying on: {count} of {total} already done")
    print("Loading the model...")
    warm_up()

    tally = {}
    for round_, name, turns in todo:
        history, records = [], []
        chat = f"{args.name}-{name}-r{round_}-{time.strftime('%H%M%S')}"
        for turn, question in enumerate(turns, 1):
            count += 1
            with sentry_sdk.isolation_scope(), sentry_sdk.new_scope():
                sentry_sdk.traces.new_trace()
                tracing.conversation(chat)
                sentry_sdk.set_attributes({"soma.test.id": name, "soma.test.turn": turn, "soma.test.round": round_})
                start = time.time()
                data = tutor_answer(question["q"], history[-8:])
                seconds = time.time() - start
            result = outcome(question, data)
            tally[result] = tally.get(result, 0) + 1
            label = name if len(turns) == 1 else f"{name}{turn}"
            print(f"[{count:3}/{total}] round {round_}  {label:>3}  {result:11}  {seconds:5.1f}s  {question['q'][:58]}", flush=True)
            records.append({
                "round": round_, "id": name, "turn": turn, "last": turn == len(turns), "chat": chat,
                "q": question["q"], "result": result, "seconds": round(seconds, 1), "data": data,
            })
            history += [{"role": "user", "content": question["q"]}, {"role": "assistant", "content": remembered(data)}]
        # Saved one whole chat at a time, so a stopped chat starts again cleanly.
        with saved.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    sentry_sdk.flush(timeout=30)
    print("\nFinished.", ", ".join(f"{k}: {v}" for k, v in sorted(tally.items())) or "Nothing left to do.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Run the same command to carry on.")
