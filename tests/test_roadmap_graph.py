"""
Equivalence partitions for RoadmapGraph.

Constructor: valid | blank title | non-str title | duplicate title |
             unknown, later or self prerequisite
Graph size:  0 | 1 | many
Path shape:  no prerequisites | chain | shared (diamond) | unrelated topic
"""

import pytest

from sc_core.roadmap_graph import RoadmapGraph

DIAMOND = [("A", []), ("B", ["A"]), ("C", ["A"]), ("D", ["B", "C"]), ("E", [])]


@pytest.mark.parametrize("entries, expected", [
    ([], ()),
    ([("A", [])], ("A",)),
    (DIAMOND, ("A", "B", "C", "D", "E")),
])
def test_size_partitions(entries, expected):
    assert RoadmapGraph(entries).titles() == expected


@pytest.mark.parametrize("entries", [
    [("", [])],
    [("   ", [])],
    [(None, [])],
    [("A", []), ("A", [])],
    [("A", ["Z"])],
    [("A", ["B"]), ("B", [])],
    [("A", ["A"])],
])
def test_invalid_partitions(entries):
    with pytest.raises(ValueError):
        RoadmapGraph(entries)


@pytest.mark.parametrize("title, path", [
    ("A", ("A",)),
    ("B", ("A", "B")),
    ("D", ("A", "B", "C", "D")),
    ("E", ("E",)),
])
def test_path_partitions(title, path):
    assert RoadmapGraph(DIAMOND).learning_path(title) == path


def test_unknown_title():
    with pytest.raises(ValueError):
        RoadmapGraph(DIAMOND).learning_path("Z")


def test_repeated_prerequisite_listed_once():
    assert RoadmapGraph([("A", []), ("B", ["A", "A"])]).learning_path("B") == ("A", "B")


def test_no_rep_exposure():
    needed = ["A"]
    entries = [("A", []), ("B", needed)]
    graph = RoadmapGraph(entries)
    needed.append("Z")
    entries.clear()
    assert graph.titles() == ("A", "B")
    assert graph.learning_path("B") == ("A", "B")
    assert isinstance(graph.titles(), tuple)


def test_from_dicts_and_objects(sample_roadmap):
    from_objects = RoadmapGraph.from_topics(sample_roadmap.topics)
    from_dicts = RoadmapGraph.from_topics([t.to_dict() for t in sample_roadmap.topics])
    last = sample_roadmap.topics[-1].title
    assert from_objects.learning_path(last) == from_dicts.learning_path(last)


def test_from_topics_checks_rep_after_construction(monkeypatch):
    checks = []
    check_rep = RoadmapGraph._check_rep

    def tracked_check_rep(self):
        checks.append(self)
        return check_rep(self)

    monkeypatch.setattr(RoadmapGraph, "_check_rep", tracked_check_rep)
    graph = RoadmapGraph.from_topics([{"title": "A", "prerequisites": []}])

    assert checks == [graph, graph]


def test_check_rep_catches_corruption():
    graph = RoadmapGraph(DIAMOND)
    graph._prereqs = graph._prereqs[:-1]
    with pytest.raises(AssertionError):
        graph.titles()
