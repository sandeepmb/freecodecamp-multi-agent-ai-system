# Phase 3: concurrent zone simulation

## Scope

The zone simulation is a separate subsystem; it does not change the existing
LangGraph study workflow. `ZoneTelemetryEngine` also supports pull-driven live
records: call `process(record)` as each reading arrives or pass an iterable to
`consume(zone_id, stream)`. Each record is evaluated immediately against the
compiled policy AST and its immutable evaluation is appended to a
`TelemetryRepository`. `snapshot()` returns the latest consistent grid.

The batch runner uses one worker per zone in a `ThreadPoolExecutor`; records
within a zone are processed sequentially, while different zones run
concurrently. All workers share the repository, whose lock makes the
read-check-append update atomic and prevents lost updates or duplicate/out-of-
order sequence numbers for a zone.

The current simulator is deterministic and local. It does not connect to
physical sensors or start a permanent background service; a caller can feed
records from its own source. A long-running sensor integration would need an
explicit lifecycle and cancellation API.

## Policy language

The existing ANTLR policy grammar accepts the zone field names below. The
parser type-checks them, and `compile_zone_policy` rejects roadmap rules;
`compile_roadmap_policy` rejects zone rules. This prevents a valid rule from
being silently ignored by the wrong evaluator.

| Field | Type | Meaning |
| --- | --- | --- |
| `zone.temperature_c` | integer | Current temperature in Celsius |
| `zone.occupancy` | integer | Current number of occupants |
| `zone.capacity` | integer | Configured zone capacity |
| `zone.over_capacity` | boolean | Whether occupancy exceeds capacity |

Example policy:

```text
require zone.temperature_c <= 40;
require zone.occupancy <= 10;
require zone.over_capacity == false;
```

## Running a simulation

From the repository root in PowerShell:

```powershell
$env:PYTHONPATH = "src"
@'
from sc_core.zone_simulation import run_zone_simulation, simulate_telemetry_stream

policy = """
require zone.temperature_c <= 40;
require zone.occupancy <= 10;
require zone.over_capacity == false;
"""
grid = run_zone_simulation({
    "north": simulate_telemetry_stream("north", [(22, 3, 10), (42, 3, 10)]),
    "south": simulate_telemetry_stream("south", [(24, 4, 12)]),
}, policy, max_workers=2)

for zone_id in grid.zone_ids():
    state = grid.get_zone_state(zone_id)
    for evaluation in state.evaluations():
        print(zone_id, evaluation.record.sequence, evaluation.violations)
'@ | python -
```

For incremental records, construct a `ZoneTelemetryEngine(policy)` and call
`process(TelemetryRecord(...))` as readings arrive. Its repository is safe to
share between threads; call `snapshot()` to read a consistent immutable view.

`simulate_telemetry_stream` creates sequence-numbered records lazily from
`(temperature_c, occupancy, capacity)` triples. The concurrent runner returns
states sorted by zone ID, while each zone's evaluations remain in source
order. Invalid telemetry, policy errors, and source iterator exceptions are
raised to the caller; workers do not convert failures into successful-looking
results.

## Construction and verification

- `TelemetryRecord` and `ZoneEvaluation` are frozen values. Evaluation
  violations are copied into tuples.
- `ZoneState` and `SystemGrid` document their abstraction functions (AF) and
  representation invariants (RI). Their public operations check the
  representation at entry and exit, and return immutable snapshots.
- `TelemetryRepository` protects shared zone histories with an `RLock` and
  performs each sequence check and immutable-state replacement atomically.
- `ZoneTelemetryEngine` compiles the DSL once, evaluates its typed rules for
  each arriving record, and publishes the result to that repository.
- `run_zone_simulation` runs independent zones concurrently through the same
  engine/repository; results are returned in sorted zone order.
- The MCP memory server also guards its shared session dictionary. Reads,
  writes, deletes, key listings, and summaries are synchronized.
- Regression tests are in `tests/test_zone_simulation.py` and
  `tests/test_policy_ast.py`. They cover value boundaries, invalid input,
  representation exposure, rule scope, source failures, and use a barrier to
  verify that separate zone streams are actually consumed concurrently.

Run the focused checks with:

```powershell
python -m pytest tests\test_zone_simulation.py tests\test_policy_ast.py tests\test_contracts.py -q
```
