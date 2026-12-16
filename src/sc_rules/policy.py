"""Compile the policy language and evaluate roadmap or zone rules."""

import operator
from collections.abc import Mapping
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
    "zone.temperature_c": int, "zone.occupancy": int, "zone.capacity": int,
    "zone.over_capacity": bool,
}
ZONE_FIELDS = frozenset({
    "zone.temperature_c", "zone.occupancy", "zone.capacity", "zone.over_capacity",
})
ROADMAP_FIELDS = frozenset(FIELD_TYPES) - ZONE_FIELDS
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


def compile_zone_policy(source):
    """
    Compile a policy containing only zone telemetry rules.

    Contract:
        Preconditions: source is policy-language text.
        Postconditions: Every returned rule refers to a zone field.
        Returns: An immutable tuple of zone rules.
        Raises: ValueError for syntax, type, or non-zone field errors.
    """
    rules = compile_policy(source)
    invalid_fields = sorted({rule.field for rule in rules if rule.field not in ZONE_FIELDS})
    if invalid_fields:
        raise ValueError(f"zone policy contains non-zone fields: {', '.join(invalid_fields)}")
    _validate_zone_rule_values(rules)
    return rules


def _validate_zone_rule_values(rules):
    for rule in rules:
        if not isinstance(rule, Rule) or rule.field not in ZONE_FIELDS:
            raise ValueError("rules must contain only compiled zone rules")
        expected_type = FIELD_TYPES[rule.field]
        if type(rule.value) is not expected_type:
            raise ValueError(f"invalid value type for {rule.field}")
        if rule.op not in OPERATORS:
            raise ValueError(f"unsupported operator: {rule.op!r}")
        if expected_type is not int and rule.op != "==":
            raise ValueError(f"{rule.field} supports only equality")


def evaluate_zone_rules(facts, rules):
    """
    Evaluate compiled zone rules against one telemetry record's facts.

    Contract:
        Preconditions: facts maps zone fields to values of their declared types;
            rules contains only rules returned by compile_zone_policy.
        Postconditions: facts and rules are unchanged.
        Returns: Failed rule descriptions, in policy order; empty if all pass.
        Raises: TypeError or ValueError if facts or rules are invalid.
    """
    if not isinstance(facts, Mapping):
        raise TypeError("facts must be a mapping")
    if not isinstance(rules, tuple):
        raise TypeError("rules must be an immutable tuple")

    _validate_zone_rule_values(rules)
    violations = []
    for rule in rules:
        expected_type = FIELD_TYPES[rule.field]
        if rule.field not in facts:
            raise ValueError(f"missing zone fact: {rule.field}")
        if type(facts[rule.field]) is not expected_type or type(rule.value) is not expected_type:
            raise TypeError(
                f"zone fact and rule value for {rule.field} must be {expected_type.__name__}"
            )
        if not OPERATORS[rule.op](facts[rule.field], rule.value):
            value = str(rule.value).lower() if isinstance(rule.value, bool) else repr(rule.value)
            violations.append(f"requires {rule.field} {rule.op} {value}")
    return tuple(violations)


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
    return compile_roadmap_policy(Path(__file__).with_name("roadmap.rules").read_text(encoding="utf-8"))


def compile_roadmap_policy(source):
    """
    Compile a policy containing only roadmap validation rules.

    Contract:
        Preconditions: source is policy-language text.
        Postconditions: Every returned rule refers to a roadmap field.
        Returns: An immutable tuple of roadmap rules.
        Raises: ValueError for syntax, type, or non-roadmap field errors.
    """
    rules = compile_policy(source)
    invalid_fields = sorted({rule.field for rule in rules if rule.field not in ROADMAP_FIELDS})
    if invalid_fields:
        raise ValueError(f"roadmap policy contains non-roadmap fields: {', '.join(invalid_fields)}")
    return rules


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
    if any(rule.field not in ROADMAP_FIELDS for rule in rules):
        raise ValueError("roadmap validation received non-roadmap rules")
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
