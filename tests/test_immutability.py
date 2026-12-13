"""
Immutability and rep exposure of the data transfer objects.

Partitions: mutate a field | mutate a collection passed in | mutate a to_dict() copy |
score below, inside (with both boundaries) and above [0, 1], and NaN.
"""

from dataclasses import FrozenInstanceError

import pytest

from graph.state import QuizQuestion, QuizResult, StudyRoadmap, Topic


def make_roadmap():
    return StudyRoadmap("g", 1, [Topic("A", "d", 30), Topic("B", "d", 30, ["A"])])


@pytest.mark.parametrize("obj, field", [
    (Topic("A", "d", 30), "status"),
    (make_roadmap(), "goal"),
    (QuizQuestion("q", "a"), "score"),
    (QuizResult("t", [], 1.0, []), "score"),
])
def test_fields_cannot_be_reassigned(obj, field):
    with pytest.raises(FrozenInstanceError):
        setattr(obj, field, "x")


def test_constructors_copy_collections():
    needed, topics, weak = ["A"], [Topic("A", "d", 30)], ["scope"]
    topic = Topic("B", "d", 30, needed)
    roadmap = StudyRoadmap("g", 1, topics)
    result = QuizResult("t", [], 0.5, weak)
    needed.append("x")
    topics.clear()
    weak.append("x")
    assert topic.prerequisites == ("A",)
    assert len(roadmap.topics) == 1
    assert result.weak_areas == ("scope",)


def test_to_dict_returns_independent_lists():
    roadmap = make_roadmap()
    data = roadmap.to_dict()
    data["topics"][1]["prerequisites"].append("x")
    data["topics"].clear()
    assert roadmap.topics[1].prerequisites == ("A",)


def test_with_topic_status_returns_new_roadmap():
    old = make_roadmap()
    new = old.with_topic_status(0, "completed")
    assert old.topics[0].status == "pending"
    assert new.topics[0].status == "completed"
    assert new.topics[1] == old.topics[1]


@pytest.mark.parametrize("index", [-1, 2])
def test_with_topic_status_rejects_bad_index(index):
    with pytest.raises(IndexError):
        make_roadmap().with_topic_status(index, "completed")


@pytest.mark.parametrize("given, stored", [
    (-0.1, 0.0), (0.0, 0.0), (0.4, 0.4), (1.0, 1.0), (85, 1.0), (float("nan"), 0.0),
])
def test_scores_are_kept_in_range(given, stored):
    assert QuizResult("t", [], given, []).score == stored
    assert QuizQuestion("q", "a", score=given).score == stored
