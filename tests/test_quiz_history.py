"""
Equivalence partitions for QuizHistory.

History size: 0 | 1 | many.  Items: QuizResult objects | dicts.
Weak areas: none | distinct | repeated across quizzes | blank.
Score: inside [0, 1] | outside (rejected).
"""

import pytest

from graph.state import QuizResult
from sc_core.quiz_history import QuizHistory


def result(topic, score, weak=()):
    return QuizResult(topic, [], score, list(weak))


def test_empty():
    history = QuizHistory()
    assert (len(history), history.average_score(), history.weak_areas()) == (0, 0.0, ())


def test_many():
    history = QuizHistory.from_results([result("A", 1.0, ["x", "y"]), result("B", 0.5, ["y", "z", " "])])
    assert len(history) == 2
    assert history.average_score() == 0.75
    assert history.weak_areas() == ("x", "y", "z")


def test_accepts_dicts():
    history = QuizHistory.from_results([result("A", 0.4, ["x"]).to_dict()])
    assert history.average_score() == 0.4


def test_add_returns_new_history():
    old = QuizHistory()
    new = old.add(result("A", 1.0))
    assert (len(old), len(new)) == (0, 1)


def test_from_results_checks_rep_after_construction(monkeypatch):
    checks = []
    check_rep = QuizHistory._check_rep

    def tracked_check_rep(self):
        checks.append(self)
        return check_rep(self)

    monkeypatch.setattr(QuizHistory, "_check_rep", tracked_check_rep)
    history = QuizHistory.from_results([])

    assert checks == [history, history]


def test_len_checks_rep_after_read(monkeypatch):
    history = QuizHistory()
    check_rep = QuizHistory._check_rep
    calls = 0

    def corrupt_after_first_check(self):
        nonlocal calls
        calls += 1
        result = check_rep(self)
        if self is history and calls == 1:
            self._entries = [("A", 2.0, ())]
        return result

    monkeypatch.setattr(QuizHistory, "_check_rep", corrupt_after_first_check)
    with pytest.raises(AssertionError):
        len(history)


@pytest.mark.parametrize("score", [-0.01, 1.01])
def test_rejects_out_of_range_dict(score):
    with pytest.raises(ValueError):
        QuizHistory.from_results([{"topic": "A", "score": score}])


def test_no_rep_exposure():
    weak = ["x"]
    data = {"topic": "A", "score": 1.0, "weak_areas": weak}
    history = QuizHistory.from_results([data])
    weak.append("y")
    assert history.weak_areas() == ("x",)


def test_check_rep_catches_corruption():
    history = QuizHistory()
    history._entries = [("A", 2.0, ())]
    with pytest.raises(AssertionError):
        history.average_score()
