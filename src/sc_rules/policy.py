"""Compile the roadmap little language and evaluate its rules on a new plan."""

import operator
from dataclasses import dataclass, field as dataclass_field
from functools import cache
from pathlib import Path

from antlr4 import CommonTokenStream, InputStream
from antlr4.error.ErrorListener import ErrorListener
from antlr4.tree.Tree import ErrorNode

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
    line: int = dataclass_field(default=0, compare=False)


@dataclass(frozen=True)
class PolicyAST:
    """Root of the syntax tree: the well-formed rules, plus errors for the rest."""

    rules: tuple[Rule, ...]
    errors: tuple[str, ...]

    def render(self):
        """
        Return the tree as indented text.

        Contract:
            Preconditions: None.
            Postconditions: self is unchanged.
            Returns: The tree as indented text.
            Raises: None.
        """
        out = ["Policy"]
        for rule in self.rules:
            value = str(rule.value).lower() if isinstance(rule.value, bool) else repr(rule.value)
            out += [f"  Require (line {rule.line})", f"    {rule.field} {rule.op} {value}"]
        return "\n".join(out)


class _Errors(ErrorListener):
    def __init__(self):
        self.messages = []
        self.lines = set()

    def syntaxError(self, recognizer, symbol, line, column, message, exc):
        self.messages.append(f"line {line}, column {column + 1}: {message}")
        self.lines.add(line)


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
        return Rule(field, op, value, ctx.start.line)


def _is_damaged(ctx, error_lines):
    """True if ANTLR had to repair or abandon this rule line."""
    if ctx.exception or not (ctx.field and ctx.op and ctx.value):
        return True
    if any(isinstance(child, ErrorNode) for child in ctx.getChildren()):
        return True
    return any(line in error_lines for line in range(ctx.start.line, ctx.stop.line + 1))


def parse_policy(source):
    """
    Build the syntax tree of a policy, recovering from mistakes.

    Never raises on bad input: each problem is listed in the tree's `errors`,
    and `rules` holds only the lines that parsed and type-checked cleanly.

    Contract:
        Preconditions: source is a str.
        Postconditions: Each problem is in errors; rules holds only clean lines.
        Returns: A new PolicyAST.
        Raises: None for bad syntax or types.
    """
    errors = _Errors()
    lexer = RoadmapPolicyLexer(InputStream(source))
    lexer.removeErrorListeners()
    lexer.addErrorListener(errors)
    parser = RoadmapPolicyParser(CommonTokenStream(lexer))
    parser.removeErrorListeners()
    parser.addErrorListener(errors)
    tree = parser.policy()

    visitor, rules, type_errors = _BuildRules(), [], []
    for line in tree.ruleLine():
        if _is_damaged(line, errors.lines):
            continue
        try:
            rules.append(visitor.visit(line))
        except ValueError as exc:
            type_errors.append(str(exc))
    return PolicyAST(tuple(rules), tuple(errors.messages + type_errors))


def compile_policy(source):
    """
    Return an immutable tuple of typed rules or raise ValueError with a location.

    Contract:
        Preconditions: source is a valid policy.
        Postconditions: Every line became one rule.
        Returns: A tuple of Rules.
        Raises: ValueError listing every problem.
    """
    tree = parse_policy(source)
    if tree.errors:
        raise ValueError("\n".join(tree.errors))
    return tree.rules


@cache
def default_policy():
    """
    Read the bundled policy once per process.

    Contract:
        Preconditions: roadmap.rules is readable and valid.
        Postconditions: The file is read at most once per process.
        Returns: A tuple of Rules.
        Raises: OSError or ValueError.
    """
    return compile_policy(Path(__file__).with_name("roadmap.rules").read_text(encoding="utf-8"))


def _check(rules, facts, location):
    for rule in rules:
        if rule.field in facts and not OPERATORS[rule.op](facts[rule.field], rule.value):
            raise ValueError(f"{location}: requires {rule.field} {rule.op} {rule.value!r}")


def validate_roadmap(plan, rules):
    """
    Check a newly generated roadmap in topic order. Raise ValueError on the first violation.

    Contract:
        Preconditions: plan has StudyRoadmap's fields; rules come from compile_policy.
        Postconditions: plan is unchanged.
        Raises: ValueError at the first violated rule.
    """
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
            "topic.prerequisites_earlier": isinstance(prerequisites, (list, tuple)) and all(
                isinstance(name, str) and name in earlier for name in prerequisites
            ),
        }, f"Topic {index}")
        earlier.add(title)
