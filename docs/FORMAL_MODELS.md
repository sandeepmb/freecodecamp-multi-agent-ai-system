# Formal models for RuleMesh

These models describe behavior the project already implements. They are
abstractions for explanation and presentation, not additional runtime
automata. The workflow model omits roadmap contents and quiz data; the DSL
DFA operates on token classes emitted by ANTLR.

## 1. Study-session finite-state machine

The LangGraph workflow can be described as a finite-state machine
`M = (Q, Σ, δ, q0, T)`:

- `Q = {START, PLANNING, APPROVAL, EXPLAINING, QUIZZING, COACHING, COMPLETED, FAILED}`
- `Σ = {start, valid_plan, planner_error, approve, reject, explanation_done, quiz_done, topics_remain, all_topics_done}`
- `q0 = START`
- `T = {COMPLETED, FAILED}` is the set of terminal states
- `δ` is the transition relation below. Each condition selects exactly one
  outgoing transition.

```mermaid
stateDiagram-v2
    [*] --> PLANNING: start
    PLANNING --> APPROVAL: valid_plan
    PLANNING --> FAILED: planner_error
    APPROVAL --> EXPLAINING: approve
    APPROVAL --> PLANNING: reject
    EXPLAINING --> QUIZZING: explanation_done
    QUIZZING --> COACHING: quiz_done
    COACHING --> EXPLAINING: topics_remain
    COACHING --> COMPLETED: all_topics_done
    COMPLETED --> [*]
    FAILED --> [*]
```

| Current state | Event or condition | Next state |
| --- | --- | --- |
| `START` | `start` | `PLANNING` |
| `PLANNING` | planner returns a valid roadmap | `APPROVAL` |
| `PLANNING` | planner reports an error | `FAILED` |
| `APPROVAL` | learner approves | `EXPLAINING` |
| `APPROVAL` | learner rejects | `PLANNING` |
| `EXPLAINING` | explanation finishes | `QUIZZING` |
| `QUIZZING` | quiz finishes | `COACHING` |
| `COACHING` | topics remain | `EXPLAINING` |
| `COACHING` | all topics are complete | `COMPLETED` |

This is a control-state abstraction: `AgentState` also carries values such as
the roadmap and current topic index. In the implementation, the planner,
approval, explanation, quiz, and coaching nodes are registered in
[`workflow.py`](../src/graph/workflow.py); conditional routing is performed
by `route_after_planner`, `route_after_approval`, and `route_after_coach`.

## 2. Token-level DFA for a policy

The policy grammar accepts one or more rules with this shape:

```text
require FIELD OPERATOR VALUE;
```

Model the parser's structural check as a DFA over ANTLR token classes:

- `Σ = {REQUIRE, FIELD_ID, OPERATOR, VALUE, SEMICOLON, OTHER}`
- `Q = {q0, q1, q2, q3, q4, q5, qdead}`
- Start state: `q0`
- Accepting state: `q5`, when the input ends after a complete rule
- `qdead` is the rejecting sink

```mermaid
stateDiagram-v2
    [*] --> q0
    q0 --> q1: REQUIRE
    q1 --> q2: FIELD_ID
    q2 --> q3: OPERATOR
    q3 --> q4: VALUE
    q4 --> q5: SEMICOLON
    q5 --> q1: REQUIRE (next rule)
    q5 --> [*]: end of input (accept)
    q0 --> qdead: unexpected token
    q1 --> qdead: unexpected token
    q2 --> qdead: unexpected token
    q3 --> qdead: unexpected token
    q4 --> qdead: unexpected token
    q5 --> qdead: unexpected token
    qdead --> qdead: any token
```

| State | `REQUIRE` | `FIELD_ID` | `OPERATOR` | `VALUE` | `SEMICOLON` | `OTHER` |
| --- | --- | --- | --- | --- | --- | --- |
| `q0` | `q1` | `qdead` | `qdead` | `qdead` | `qdead` | `qdead` |
| `q1` | `qdead` | `q2` | `qdead` | `qdead` | `qdead` | `qdead` |
| `q2` | `qdead` | `qdead` | `q3` | `qdead` | `qdead` | `qdead` |
| `q3` | `qdead` | `qdead` | `qdead` | `q4` | `qdead` | `qdead` |
| `q4` | `qdead` | `qdead` | `qdead` | `qdead` | `q5` | `qdead` |
| `q5` | `q1` | `qdead` | `qdead` | `qdead` | `qdead` | `qdead` |
| `qdead` | `qdead` | `qdead` | `qdead` | `qdead` | `qdead` | `qdead` |

For example, `require zone.temperature_c <= 40;` follows
`q0 → q1 → q2 → q3 → q4 → q5` and is accepted at end of input. The rule
`require zone.temperature_c <= ;` has no `VALUE` at `q3`, so it is rejected
by the idealized recognizer.

This DFA checks token order, not rule meaning. ANTLR's lexer handles
characters, whitespace, and comments; the grammar is in
[`RoadmapPolicy.g4`](../src/sc_rules/RoadmapPolicy.g4). The visitor and
compilers in [`policy.py`](../src/sc_rules/policy.py) then enforce field and
value types and distinguish roadmap rules from zone rules. `parse_policy`
collects syntax errors for diagnostics, while strict compilation rejects a
policy containing errors.

## 3. Live telemetry processing state machine

For one record, `ZoneTelemetryEngine` follows this lifecycle:

```mermaid
stateDiagram-v2
    [*] --> RECORD_READY: record received
    RECORD_READY --> EVALUATED: compiled rules applied
    RECORD_READY --> REJECTED: wrong record type or zone
    EVALUATED --> APPENDING: acquire repository lock
    APPENDING --> PUBLISHED: sequence accepted and immutable state replaced
    APPENDING --> REJECTED: duplicate or out-of-order sequence
    PUBLISHED --> [*]
    REJECTED --> [*]: error propagates to caller
```

The repository lock covers the sequence check and state replacement, so two
threads cannot both append conflicting sequence numbers based on the same
stale state. A policy violation is **not** a processing failure: it is stored
in the resulting `ZoneEvaluation`. Invalid records, zone mismatches, and
duplicate or out-of-order sequences are reported as errors instead.

The engine and repository are implemented in
[`zone_simulation.py`](../src/sc_core/zone_simulation.py). Batch simulation
uses a thread pool for independent zone streams; records within each consumed
stream retain their order.

## Worked example: policy to telemetry result

Consider this zone policy:

```text
require zone.temperature_c <= 40;
require zone.over_capacity == false;
```

For the first line, the token DFA reads
`REQUIRE → FIELD_ID → OPERATOR → VALUE → SEMICOLON` and ends in `q5`.
ANTLR builds a typed `Rule` for the AST. The zone compiler confirms that the
field belongs to the zone domain and the integer value is compatible with
`<=`.

Now process `TelemetryRecord("north", 0, 42, 11, 10)`:

| Fact | Value |
| --- | --- |
| `zone.temperature_c` | `42` |
| `zone.occupancy` | `11` |
| `zone.capacity` | `10` |
| `zone.over_capacity` | `true` |

The evaluator returns two violations: `zone.temperature_c <= 40` and
`zone.over_capacity == false`. The evaluation is still appended to the
repository because a rule violation is recorded data, not an engine failure.
The repository lock protects the sequence check and append.

## Suggested five-slide presentation

1. **Project and formal-methods map** — show where the session workflow,
   policy language, and live telemetry engine fit in RuleMesh.
2. **Study-session FSM** — explain planner error handling, learner approval
   and rejection, and the loop to the next topic.
3. **Policy DFA** — walk through
   `REQUIRE → FIELD_ID → OPERATOR → VALUE → SEMICOLON` and point out the
   accepting and rejecting states.
4. **AST to telemetry** — use the worked example above to show parsing,
   typed-rule validation, and evaluation against one record.
5. **Thread-safe execution** — show independent zone streams running in
   parallel and the repository lock protecting each shared append.

## Short presentation talk track

> Three finite-state views explain RuleMesh. The session FSM shows how a
> learner moves through planning, approval, study, quiz, and coaching. The
> policy DFA recognizes the token structure of each `require` rule. The
> telemetry lifecycle shows a rule being evaluated and its result safely
> published. These diagrams abstract the code: the workflow and parser use
> LangGraph and ANTLR rather than hand-written automata.
