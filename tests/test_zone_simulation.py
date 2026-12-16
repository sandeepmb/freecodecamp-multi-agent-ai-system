"""Partition and concurrency tests for the simulated zone subsystem."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from threading import Barrier
from types import MappingProxyType

import pytest

from sc_core.zone_simulation import (
    SystemGrid,
    TelemetryRecord,
    ZoneAgentWorker,
    ZoneEvaluation,
    ZoneState,
    ZoneTelemetryEngine,
    run_zone_simulation,
    simulate_telemetry_stream,
)
from sc_rules.policy import compile_zone_policy, evaluate_zone_rules


SAFE_POLICY = """\
require zone.temperature_c <= 40;
require zone.occupancy <= 10;
require zone.over_capacity == false;
"""


def test_policy_is_evaluated_for_every_stream_record():
    state = ZoneAgentWorker("north", compile_zone_policy(SAFE_POLICY)).run([
        TelemetryRecord("north", 0, 40, 10, 10),
        TelemetryRecord("north", 1, 41, 11, 10),
    ])

    evaluations = state.evaluations()
    assert len(evaluations) == 2
    assert evaluations[0].violations == ()
    assert evaluations[1].violations == (
        "requires zone.temperature_c <= 40",
        "requires zone.occupancy <= 10",
        "requires zone.over_capacity == false",
    )


def test_simulation_runs_zone_streams_concurrently_and_orders_results():
    barrier = Barrier(2)

    def synchronized_stream(zone_id):
        barrier.wait(timeout=3)
        yield TelemetryRecord(zone_id, 0, 20, 1, 4)

    grid = run_zone_simulation(
        {
            "west": synchronized_stream("west"),
            "east": synchronized_stream("east"),
        },
        SAFE_POLICY,
        max_workers=2,
    )

    assert grid.zone_ids() == ("east", "west")
    assert all(grid.get_zone_state(zone).evaluations()[0].violations == ()
               for zone in grid.zone_ids())


def test_live_engine_executes_policy_and_rejects_duplicate_sequences():
    engine = ZoneTelemetryEngine(SAFE_POLICY)
    safe = engine.process(TelemetryRecord("north", 0, 20, 1, 4))
    unsafe = engine.process(TelemetryRecord("north", 1, 41, 12, 4))

    assert safe.violations == ()
    assert unsafe.violations == (
        "requires zone.temperature_c <= 40",
        "requires zone.occupancy <= 10",
        "requires zone.over_capacity == false",
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        engine.process(TelemetryRecord("north", 1, 20, 1, 4))
    assert len(engine.snapshot().get_zone_state("north").evaluations()) == 2


def test_live_engine_publishes_concurrent_zone_streams_without_lost_updates():
    engine = ZoneTelemetryEngine(SAFE_POLICY)
    barrier = Barrier(3)

    def consume_zone(zone_id):
        barrier.wait(timeout=3)
        records = (
            TelemetryRecord(zone_id, sequence, 20, 1, 4)
            for sequence in range(20)
        )
        return engine.consume(zone_id, records)

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [
            executor.submit(consume_zone, zone_id)
            for zone_id in ("west", "east", "north")
        ]
        assert all(len(future.result()) == 20 for future in futures)

    snapshot = engine.snapshot()
    assert snapshot.zone_ids() == ("east", "north", "west")
    assert all(
        len(snapshot.get_zone_state(zone_id).evaluations()) == 20
        for zone_id in snapshot.zone_ids()
    )


def test_worker_rejects_mismatched_zone_and_nonincreasing_sequence():
    worker = ZoneAgentWorker("north", compile_zone_policy(SAFE_POLICY))
    with pytest.raises(ValueError, match="belongs to zone"):
        worker.run([TelemetryRecord("south", 0, 20, 1, 4)])

    with pytest.raises(ValueError, match="strictly increasing"):
        worker.run([
            TelemetryRecord("north", 2, 20, 1, 4),
            TelemetryRecord("north", 2, 21, 1, 4),
        ])


def test_worker_propagates_stream_errors():
    def broken_stream():
        yield TelemetryRecord("north", 0, 20, 1, 4)
        raise RuntimeError("simulated source failed")

    worker = ZoneAgentWorker("north", compile_zone_policy(SAFE_POLICY))
    with pytest.raises(RuntimeError, match="simulated source failed"):
        worker.run(broken_stream())


def test_telemetry_boundaries_and_validation():
    assert TelemetryRecord("north", 0, -20, 0, 1).occupancy == 0
    assert TelemetryRecord("north", 1, 0, 1, 1).capacity == 1
    with pytest.raises(ValueError):
        TelemetryRecord(" ", 0, 20, 0, 1)
    with pytest.raises(ValueError):
        TelemetryRecord("north", -1, 20, 0, 1)
    with pytest.raises(ValueError):
        TelemetryRecord("north", 0, 20, 0, 0)


def test_simulator_yields_numbered_events_lazily():
    consumed = []

    def readings():
        consumed.append(True)
        yield (25, 2, 5)
        consumed.append(True)
        yield (26, 3, 5)

    stream = simulate_telemetry_stream("north", readings())
    assert consumed == []
    assert [record.sequence for record in stream] == [0, 1]
    assert len(consumed) == 2


def test_adt_inputs_are_copied_and_outputs_are_immutable():
    violations = ["too hot"]
    evaluation = ZoneEvaluation(TelemetryRecord("north", 0, 50, 0, 1), violations)
    violations.append("changed")
    state = ZoneState("north").with_evaluation(evaluation)
    states = [state]
    grid = SystemGrid(states)
    states.clear()

    assert grid.zone_ids() == ("north",)
    assert grid.get_zone_state("north").evaluations()[0].violations == ("too hot",)
    with pytest.raises(AttributeError):
        grid.zone_ids().append("south")
    with pytest.raises(FrozenInstanceError):
        evaluation.violations = ()


def test_system_grid_rejects_duplicate_zone_ids():
    with pytest.raises(ValueError, match="duplicate zone"):
        SystemGrid([ZoneState("north"), ZoneState("north")])


def test_policy_rejects_non_zone_fields_and_bad_syntax():
    with pytest.raises(ValueError, match="zone"):
        compile_zone_policy("require plan.weeks >= 1;")
    with pytest.raises(ValueError, match="line"):
        compile_zone_policy("require zone.temperature_c <= ;")


def test_zone_evaluator_accepts_read_only_facts_and_checks_fact_types():
    rules = compile_zone_policy("require zone.temperature_c <= 40;")
    assert evaluate_zone_rules(
        MappingProxyType({"zone.temperature_c": 40}),
        rules,
    ) == ()
    with pytest.raises(TypeError, match="must be int"):
        evaluate_zone_rules({"zone.temperature_c": True}, rules)


def test_system_grid_updates_persistently_and_reports_unknown_zone():
    old_state = ZoneState("north")
    grid = SystemGrid([old_state])
    new_state = old_state.with_evaluation(
        ZoneEvaluation(TelemetryRecord("north", 0, 20, 1, 4))
    )
    updated = grid.with_zone_state(new_state)

    assert grid.get_zone_state("north").evaluations() == ()
    assert len(updated.get_zone_state("north").evaluations()) == 1
    with pytest.raises(ValueError, match="unknown zone"):
        grid.get_zone_state("south")


def test_grid_rep_invariant_detects_corruption():
    grid = SystemGrid([ZoneState("north")])
    grid._states = [ZoneState("north")]
    with pytest.raises(AssertionError):
        grid.zone_ids()


def test_zone_state_rep_invariant_detects_corruption():
    state = ZoneState("north")
    state._evaluations = []
    with pytest.raises(AssertionError):
        state.evaluations()
