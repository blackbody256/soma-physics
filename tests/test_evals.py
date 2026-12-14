import pytest

from evals.run import has_number, outcome


def answered(text, steps=(), in_syllabus=True):
    return {"answer": text, "worked_steps": list(steps), "in_syllabus": in_syllabus}


@pytest.mark.parametrize("text, number, unit, expected", [
    ("The pressure is 80,000 Pa.", 80000, "Pa", True),
    ("The pressure is 80 000 pascals.", 80000, "Pa", True),
    (r"$P = 2000 \text{ Pa}$", 2000, "Pa", True),
    ("It stretches 10 cm.", 10, "cm", True),
    ("The load is 10 N.", 10, "cm", False),  # right number, wrong quantity
    ("He sits 1.5 metres away.", 1.5, "m", True),
    ("He sits 15 m away.", 1.5, "m", False),
])
def test_numbers(text, number, unit, expected):
    assert has_number(text, number, unit) is expected


def test_outcomes():
    ask = {"answer": True, "any": ["conduct"]}
    refuse = {"answer": False}
    assert outcome(ask, answered("By conduction.")) == "correct"
    assert outcome(ask, answered("Heat moves along the spoon.")) == "check"  # for a person, not "wrong"
    assert outcome(ask, answered("Outside the syllabus, but conduction.", in_syllabus=False)) == "refused"
    assert outcome(refuse, answered("Outside the syllabus.", in_syllabus=False)) == "correct"
    assert outcome(refuse, answered("x = 7")) == "not refused"
