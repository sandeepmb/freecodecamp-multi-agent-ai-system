"""
AST construction and syntax error recovery.

Partitions: valid | empty | missing semicolon | unknown characters | garbage line |
type error.  Position of the bad line: first | middle | last.
"""

import pytest

from sc_rules.policy import (
    compile_policy,
    compile_roadmap_policy,
    compile_zone_policy,
    parse_policy,
    validate_roadmap,
)
from graph.state import StudyRoadmap, Topic

A = "require plan.weeks >= 1;"
B = "require plan.weeks <= 12;"


def fields(tree):
    return [(rule.field, rule.op, rule.value, rule.line) for rule in tree.rules]


def test_valid_tree():
    tree = parse_policy(f"{A}\n{B}")
    assert tree.errors == ()
    assert fields(tree) == [("plan.weeks", ">=", 1, 1), ("plan.weeks", "<=", 12, 2)]


def test_render():
    assert parse_policy(A).render() == "Policy\n  Require (line 1)\n    plan.weeks >= 1"


@pytest.mark.parametrize("bad", [
    "require plan.weeks >= 1",
    "require plan.weeks >= @;",
    "banana;",
    "require plan.weeks == true;",
    "require plan.weeks >= ;",
])
@pytest.mark.parametrize("position", [0, 1, 2])
def test_recovers_and_keeps_good_rules(bad, position):
    lines = [A, B]
    lines.insert(position, bad)
    tree = parse_policy("\n".join(lines))
    assert tree.errors
    kept = [(op, value) for _, op, value, _ in fields(tree)]
    assert all(rule in [(">=", 1), ("<=", 12)] for rule in kept)
    assert ("<=", 12) in kept or position == 1
    with pytest.raises(ValueError):
        compile_policy("\n".join(lines))


def test_empty_source_is_reported_not_raised():
    tree = parse_policy("")
    assert tree.rules == () and tree.errors


def test_zone_and_roadmap_compilers_reject_other_domain_fields():
    assert compile_zone_policy("require zone.temperature_c <= 40;")[0].field == "zone.temperature_c"
    assert compile_roadmap_policy(A)[0].field == "plan.weeks"
    with pytest.raises(ValueError, match="non-zone"):
        compile_zone_policy(A)
    with pytest.raises(ValueError, match="non-roadmap"):
        compile_roadmap_policy("require zone.temperature_c <= 40;")


def test_roadmap_evaluator_rejects_zone_rules():
    plan = StudyRoadmap("learn", 1, [Topic("Basics", "Learn basics", 30)])
    rules = compile_policy("require zone.temperature_c <= 40;")
    with pytest.raises(ValueError, match="non-roadmap"):
        validate_roadmap(plan, rules)
