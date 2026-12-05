"""Compile the roadmap little language and evaluate its rules on a new plan."""

import operator
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from antlr4 import CommonTokenStream, InputStream
from antlr4.error.ErrorListener import ErrorListener

from sc_rules.generated.RoadmapPolicyLexer import RoadmapPolicyLexer
from sc_rules.generated.RoadmapPolicyParser import RoadmapPolicyParser
from sc_rules.generated.RoadmapPolicyVisitor import RoadmapPolicyVisitor


FIELD_TYPES = {
    "plan.has_goal": bool, "plan.weeks": int, "plan.weekly_hours": int,
    "plan.topic_count": int, "topic.has_title": bool, "topic.has_description": bool,
    "topic.minutes": int, "topic.status": str, "topic.unique_title": bool,
    "topic.prerequisites_earlier": bool,
}
OPERATORS = {"==": operator.eq, ">=": operator.ge, "<=": operator.le}


@dataclass(frozen=True)
class Rule:
    field: str
    op: str
    value: int | bool | str


class _Errors(ErrorListener):
    def __init__(self):
        self.messages = []

    def syntaxError(self, recognizer, symbol, line, column, message, exc):
        self.messages.append(f"line {line}, column {column + 1}: {message}")


class _BuildRules(RoadmapPolicyVisitor):
    def visitRuleLine(self, ctx):
        field, op = ctx.field.text, ctx.op.text
        raw = ctx.value.text
        if ctx.INT():
            value = int(raw)
        elif ctx.STRING():
            value = raw[1:-1]
        else:
            value = raw == "true"
        if FIELD_TYPES.get(field) is not type(value) or (op != "==" and type(value) is not int):
            raise ValueError(f"line {ctx.start.line}: invalid field, operator or value for {field}")
        return Rule(field, op, value)


def compile_policy(source):
    """Return an immutable tuple of typed rules or raise ValueError with a location."""
    errors = _Errors()
    lexer = RoadmapPolicyLexer(InputStream(source))
    lexer.removeErrorListeners()
    lexer.addErrorListener(errors)
    parser = RoadmapPolicyParser(CommonTokenStream(lexer))
    parser.removeErrorListeners()
    parser.addErrorListener(errors)
    tree = parser.policy()
    if errors.messages:
        raise ValueError("\n".join(errors.messages))
    visitor = _BuildRules()
    return tuple(visitor.visit(line) for line in tree.ruleLine())


@cache
def default_policy():
    """Read the bundled policy once per process."""
    return compile_policy(Path(__file__).with_name("roadmap.rules").read_text(encoding="utf-8"))


def _check(rules, facts, location):
    for rule in rules:
        if rule.field in facts and not OPERATORS[rule.op](facts[rule.field], rule.value):
            raise ValueError(f"{location}: requires {rule.field} {rule.op} {rule.value!r}")


def validate_roadmap(plan, rules):
    """Check a newly generated roadmap in topic order. Raise ValueError on the first violation."""
    _check(rules, {
        "plan.has_goal": isinstance(plan.goal, str) and bool(plan.goal.strip()),
        "plan.weeks": plan.total_weeks, "plan.weekly_hours": plan.weekly_hours,
        "plan.topic_count": len(plan.topics),
    }, "Roadmap")
    earlier = set()
    for index, topic in enumerate(plan.topics, 1):
        title = topic.title if isinstance(topic.title, str) else ""
        prerequisites = topic.prerequisites
        _check(rules, {
            "topic.has_title": bool(title.strip()),
            "topic.has_description": isinstance(topic.description, str) and bool(topic.description.strip()),
            "topic.minutes": topic.estimated_minutes,
            "topic.status": topic.status,
            "topic.unique_title": title not in earlier,
            "topic.prerequisites_earlier": isinstance(prerequisites, list) and all(
                isinstance(name, str) and name in earlier for name in prerequisites
            ),
        }, f"Topic {index}")
        earlier.add(title)
