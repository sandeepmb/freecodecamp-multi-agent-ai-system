# Phase 1: core design and verification

| Concept | Where | Why this way |
| --- | --- | --- |
| UML and architecture | `UML.md`, `ARCHITECTURE.md` | Domain, language, agent and flow views |
| Defensive contracts | `Contract:` block in every public function and method | `tests/test_contracts.py` fails if one is missing |
| Equivalence partitioning | header of each test file below | One case per class of input, plus boundaries |
| Immutability and copying | `src/graph/state.py` | Frozen dataclasses with tuples |
| Recursive search | `RoadmapGraph._visit` | Orders everything needed before a topic |

## Contracts
Python has no Javadoc. Each docstring states preconditions, postconditions,
returns and raises. A contract is documentation: not every precondition is
checked at run time.

## Immutability
- `Topic`, `StudyRoadmap`, `QuizQuestion`, `QuizResult` cannot be reassigned.
- List arguments are copied into tuples; `to_dict()` returns fresh lists.
- Changes return new objects (`with_topic_status`).
- Scores are clamped to [0, 1], because they come from a language model.
- `AgentState` itself is a LangGraph dict. Nodes return new values for it.

## Recursion
`learning_path(t)` is a depth-first, post-order search.
- **Base cases:** the topic was already visited, or has no prerequisites.
- **Termination:** by the rep invariant a prerequisite has a smaller index than
  its topic. The index strictly decreases on each call and cannot go below 0.
- **Cost:** each topic is visited once.

## Partitions

| Test file | Partitions |
| --- | --- |
| `test_roadmap_graph.py` | empty, one, many; chain, diamond, unrelated; blank, duplicate, unknown or later prerequisite |
| `test_immutability.py` | reassign, mutate input, mutate output; score below, inside, above, NaN |
| `test_quiz_history.py` | history of 0, 1, many; objects and dicts; repeated and blank concepts |
| `test_policy_ast.py` | each kind of bad line in first, middle and last position |
| `test_zone_simulation.py` | telemetry boundaries, invalid streams, rule failures, overlap, ADT exposure |

## Test-first record
The immutability, quiz history, AST and contract tests were written and seen to
fail before their code. The new ADT invariant-boundary regression tests were
also written before their fixes. The older tests, and the original
`RoadmapGraph`, were not written test-first; these later tests do not change
that history.
