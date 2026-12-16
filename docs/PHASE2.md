# Phase 2: data abstraction and parsing

## ADTs

| ADT | Abstraction function | Rep invariant |
| --- | --- | --- |
| `RoadmapGraph` | titles in study order, each with the topics it needs | unique nonblank titles; prerequisites are distinct earlier titles |
| `QuizHistory` | quiz outcomes, oldest first | 0 <= score <= 1; weak concepts distinct and nonblank |

The full AF, RI and safety argument are in each class docstring. `_check_rep()`
runs through `assert` at the start and end of public instance operations.
Constructors and factories validate the representation after it exists.
`python -O` turns these checks off.

## Representation exposure
Fields are private and hold only immutable values. Inputs are copied and
outputs are tuples or numbers. Tests mutate the caller's data and check that
the object does not change. Python cannot forbid access to `_fields`; the
corruption tests use that on purpose to show `_check_rep` catches it.

## Grammar
`src/sc_rules/RoadmapPolicy.g4`; rules live in `roadmap.rules`.

    policy   := ruleLine+
    ruleLine := 'require' FIELD ('==' | '>=' | '<=') VALUE ';'

## AST and traversal
`parse_policy(source)` walks the ANTLR parse tree with a visitor and builds
`PolicyAST`, a root with one `Rule` node per line:

    Policy
      Require (line 1)
        plan.weeks >= 1

## Syntax errors
- `parse_policy` never raises on bad text. It lists errors with line numbers and
  keeps the undamaged rules.
- ANTLR may lose a neighbouring line while resynchronising (for example after a
  missing `;`), so a partial tree is for diagnostics only.
- `compile_policy`, used by the application, is strict: any error rejects the
  whole policy, so a typo cannot silently drop a rule.
- The planner reports that error in its state instead of crashing.

Phase 3 extends the same grammar with typed `zone.*` fields. Use
`compile_zone_policy` for zone rules and `compile_roadmap_policy` for roadmap
rules; each rejects fields belonging to the other domain.
