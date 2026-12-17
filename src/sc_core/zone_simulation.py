"""Concurrent evaluation of parsed policy rules over simulated zone telemetry."""

from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import RLock

from sc_rules.policy import (
    FIELD_TYPES,
    ZONE_FIELDS,
    Rule,
    compile_zone_policy,
    evaluate_zone_rules,
)


@dataclass(frozen=True)
class TelemetryRecord:
    """Immutable reading from one simulated zone."""

    zone_id: str
    sequence: int
    temperature_c: int
    occupancy: int
    capacity: int

    def __post_init__(self):
        if not isinstance(self.zone_id, str):
            raise TypeError("zone_id must be text")
        if not self.zone_id.strip():
            raise ValueError("zone_id must be nonblank")
        for field in ("sequence", "temperature_c", "occupancy", "capacity"):
            if type(getattr(self, field)) is not int:
                raise TypeError(f"{field} must be an integer")
        if self.sequence < 0:
            raise ValueError("sequence must be nonnegative")
        if self.occupancy < 0:
            raise ValueError("occupancy must be nonnegative")
        if self.capacity < 1:
            raise ValueError("capacity must be positive")


@dataclass(frozen=True)
class ZoneEvaluation:
    """Immutable result of evaluating one telemetry record."""

    record: TelemetryRecord
    violations: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.record, TelemetryRecord):
            raise TypeError("record must be a TelemetryRecord")
        if isinstance(self.violations, str):
            raise TypeError("violations must be a collection of messages")
        violations = tuple(self.violations)
        if any(not isinstance(message, str) or not message.strip() for message in violations):
            raise ValueError("violations must contain nonblank strings")
        object.__setattr__(self, "violations", violations)


class ZoneState:
    """
    Persistent history for a single zone.

    Abstraction function:
        AF(_zone_id, _evaluations) is the zone's ordered sequence of accepted
        telemetry records and their policy evaluation results.

    Representation invariant:
        - _zone_id is nonblank text
        - _evaluations is a tuple of ZoneEvaluation values for _zone_id
        - event sequence numbers are strictly increasing

    Representation exposure:
        The stored sequence and all of its members are immutable. Updates
        return a new ZoneState and accessors return the tuple itself.
    """

    __slots__ = ("_zone_id", "_evaluations")

    def __init__(self, zone_id: str, evaluations: Iterable[ZoneEvaluation] = ()):
        """
        Create a zone state, copying and validating its evaluation history.

        Contract:
            Preconditions: zone_id is nonblank; evaluations belong to zone_id
                and have strictly increasing sequence numbers.
            Postconditions: the state owns an immutable copy of evaluations.
            Raises: TypeError for invalid argument types; ValueError for an
                invalid identifier or event order.
        """
        if not isinstance(zone_id, str):
            raise TypeError("zone_id must be text")
        if not zone_id.strip():
            raise ValueError("zone_id must be nonblank")
        self._zone_id = zone_id
        self._evaluations = tuple(evaluations)
        previous_sequence = -1
        for evaluation in self._evaluations:
            if not isinstance(evaluation, ZoneEvaluation):
                raise TypeError("evaluations must contain ZoneEvaluation values")
            if evaluation.record.zone_id != zone_id:
                raise ValueError("every evaluation must belong to this zone")
            if evaluation.record.sequence <= previous_sequence:
                raise ValueError("event sequence numbers must be strictly increasing")
            previous_sequence = evaluation.record.sequence
        assert self._check_rep()

    @property
    def zone_id(self) -> str:
        """
        Return this state's zone identifier.

        Contract:
            Preconditions: the representation invariant holds.
            Postconditions: self is unchanged.
            Returns: The zone identifier.
            Raises: AssertionError if the representation invariant is broken.
        """
        assert self._check_rep()
        result = self._zone_id
        assert self._check_rep()
        return result

    def _check_rep(self) -> bool:
        assert isinstance(self._zone_id, str) and self._zone_id.strip()
        assert isinstance(self._evaluations, tuple)
        previous_sequence = -1
        for evaluation in self._evaluations:
            assert isinstance(evaluation, ZoneEvaluation)
            assert evaluation.record.zone_id == self._zone_id
            assert evaluation.record.sequence > previous_sequence
            previous_sequence = evaluation.record.sequence
        return True

    def evaluations(self) -> tuple[ZoneEvaluation, ...]:
        """
        Return this zone's evaluations in stream order.

        Contract:
            Preconditions: the representation invariant holds.
            Postconditions: self is unchanged.
            Returns: An immutable tuple of evaluations.
            Raises: AssertionError if the representation invariant is broken.
        """
        assert self._check_rep()
        result = self._evaluations
        assert self._check_rep()
        return result

    def with_evaluation(self, evaluation: ZoneEvaluation) -> "ZoneState":
        """
        Return a new state with one evaluation appended.

        Contract:
            Preconditions: evaluation belongs to this zone and follows the
                current last sequence number.
            Postconditions: self is unchanged; the returned state contains
                evaluation as its final entry.
            Returns: A new ZoneState.
            Raises: TypeError for a non-ZoneEvaluation; ValueError for a
                different zone or nonincreasing sequence number.
        """
        assert self._check_rep()
        if not isinstance(evaluation, ZoneEvaluation):
            raise TypeError("evaluation must be a ZoneEvaluation")
        if evaluation.record.zone_id != self._zone_id:
            raise ValueError(
                f"record belongs to zone {evaluation.record.zone_id!r}, "
                f"not {self._zone_id!r}"
            )
        if (
            self._evaluations
            and evaluation.record.sequence <= self._evaluations[-1].record.sequence
        ):
            raise ValueError("event sequence numbers must be strictly increasing")
        result = type(self)(self._zone_id, self._evaluations + (evaluation,))
        assert result._check_rep()
        assert self._check_rep()
        return result


class SystemGrid:
    """
    Immutable ADT mapping zone identifiers to their current states.

    Abstraction function:
        AF(_states) is the finite mapping from each state's zone_id to that
        ZoneState.

    Representation invariant:
        - _states is a tuple of ZoneState instances
        - zone identifiers are unique

    Representation exposure:
        States are immutable-by-convention ADTs backed by immutable tuples;
        input collections are copied and all returned collections are tuples.
    """

    __slots__ = ("_states",)

    def __init__(self, states: Iterable[ZoneState] = ()):
        """
        Create a grid from zone states.

        Contract:
            Preconditions: each state is a valid ZoneState with a unique ID.
            Postconditions: states are stored as an immutable tuple.
            Raises: TypeError for a non-ZoneState; ValueError for duplicate IDs.
        """
        self._states = tuple(states)
        identifiers = []
        for state in self._states:
            if not isinstance(state, ZoneState):
                raise TypeError("states must contain only ZoneState values")
            if state.zone_id in identifiers:
                raise ValueError(f"duplicate zone: {state.zone_id!r}")
            identifiers.append(state.zone_id)
        assert self._check_rep()

    def _check_rep(self) -> bool:
        assert isinstance(self._states, tuple)
        assert all(isinstance(state, ZoneState) for state in self._states)
        identifiers = [state.zone_id for state in self._states]
        assert len(identifiers) == len(set(identifiers))
        return True

    def zone_ids(self) -> tuple[str, ...]:
        """
        Return zone identifiers in grid order.

        Contract:
            Preconditions: the representation invariant holds.
            Postconditions: self is unchanged.
            Returns: An immutable tuple of zone identifiers.
            Raises: AssertionError if the representation invariant is broken.
        """
        assert self._check_rep()
        result = tuple(state.zone_id for state in self._states)
        assert self._check_rep()
        return result

    def get_zone_state(self, zone_id: str) -> ZoneState:
        """
        Return the state for a zone.

        Contract:
            Preconditions: zone_id is a string.
            Postconditions: self is unchanged.
            Returns: The matching ZoneState.
            Raises: TypeError for a non-string ID; ValueError if the zone is absent.
        """
        assert self._check_rep()
        if not isinstance(zone_id, str):
            raise TypeError("zone_id must be text")
        for state in self._states:
            if state.zone_id == zone_id:
                result = state
                assert self._check_rep()
                return result
        raise ValueError(f"unknown zone: {zone_id!r}")

    def with_zone_state(self, state: ZoneState) -> "SystemGrid":
        """
        Return a grid with a zone state added or replaced.

        Contract:
            Preconditions: state is a valid ZoneState.
            Postconditions: self is unchanged; the result maps its ID to state.
            Returns: A new SystemGrid.
            Raises: TypeError if state is not a ZoneState.
        """
        assert self._check_rep()
        if not isinstance(state, ZoneState):
            raise TypeError("state must be a ZoneState")
        states = tuple(
            state if previous.zone_id == state.zone_id else previous
            for previous in self._states
        )
        if state.zone_id not in self.zone_ids():
            states += (state,)
        result = type(self)(states)
        assert result._check_rep()
        assert self._check_rep()
        return result


class ZoneAgentWorker:
    """Consumes one zone's telemetry stream and evaluates compiled rules."""

    __slots__ = ("_zone_id", "_rules")

    def __init__(self, zone_id: str, rules: Iterable[Rule]):
        """
        Create a worker using compiled zone rules.

        Contract:
            Preconditions: zone_id is nonblank and rules contains only rules
                returned by compile_zone_policy.
            Postconditions: the worker owns a tuple copy of rules.
            Raises: TypeError for invalid types; ValueError for a blank ID or
                rules containing non-zone rules.
        """
        if not isinstance(zone_id, str):
            raise TypeError("zone_id must be text")
        if not zone_id.strip():
            raise ValueError("zone_id must be nonblank")
        self._zone_id = zone_id
        self._rules = tuple(rules)
        for rule in self._rules:
            if not isinstance(rule, Rule) or rule.field not in ZONE_FIELDS:
                raise ValueError("rules must contain only compiled zone rules")
            expected_type = FIELD_TYPES[rule.field]
            if type(rule.value) is not expected_type:
                raise ValueError(f"invalid value type for {rule.field}")
            if rule.op not in {"==", ">=", "<="}:
                raise ValueError(f"unsupported operator: {rule.op!r}")
            if expected_type is not int and rule.op != "==":
                raise ValueError(f"{rule.field} supports only equality")

    def run(self, stream: Iterable[TelemetryRecord]) -> ZoneState:
        """
        Consume and evaluate one zone's stream in sequence order.

        Contract:
            Preconditions: stream yields TelemetryRecord values for this zone
                with strictly increasing sequence numbers.
            Postconditions: each input record has one evaluation in the result.
            Returns: The completed state for this worker's zone.
            Raises: TypeError or ValueError for invalid records; source
                exceptions propagate unchanged.
        """
        evaluations = []
        previous_sequence = -1
        for record in stream:
            if not isinstance(record, TelemetryRecord):
                raise TypeError("stream must yield TelemetryRecord values")
            if record.zone_id != self._zone_id:
                raise ValueError(
                    f"record belongs to zone {record.zone_id!r}, not {self._zone_id!r}"
                )
            if record.sequence <= previous_sequence:
                raise ValueError("event sequence numbers must be strictly increasing")
            evaluations.append(_evaluate_record(record, self._rules))
            previous_sequence = record.sequence
        return ZoneState(self._zone_id, evaluations)


def _evaluate_record(record: TelemetryRecord, rules: tuple[Rule, ...]) -> ZoneEvaluation:
    facts = {
        "zone.temperature_c": record.temperature_c,
        "zone.occupancy": record.occupancy,
        "zone.capacity": record.capacity,
        "zone.over_capacity": record.occupancy > record.capacity,
    }
    return ZoneEvaluation(record, evaluate_zone_rules(facts, rules))


class TelemetryRepository:
    """Thread-safe repository of immutable per-zone telemetry histories."""

    def __init__(self):
        self._states: dict[str, ZoneState] = {}
        self._lock = RLock()

    def append(self, evaluation: ZoneEvaluation) -> ZoneState:
        """
        Atomically append an evaluation, enforcing per-zone sequence order.

        Contract:
            Preconditions: evaluation is a valid ZoneEvaluation whose sequence
                exceeds the last stored sequence for its zone, if one exists.
            Postconditions: The zone's history is created or replaced atomically
                with evaluation as its final entry. Previously returned states
                and other zones' histories are unaffected by this append.
            Returns: The newly stored ZoneState for the zone.
            Raises: TypeError if evaluation is not a ZoneEvaluation. ValueError
                if its sequence does not exceed the last stored sequence.
                AssertionError if a ZoneState invariant check fails.
        """
        if not isinstance(evaluation, ZoneEvaluation):
            raise TypeError("evaluation must be a ZoneEvaluation")
        zone_id = evaluation.record.zone_id
        with self._lock:
            current = self._states.get(zone_id)
            if current is None:
                current = ZoneState(zone_id)
            updated = current.with_evaluation(evaluation)
            self._states[zone_id] = updated
            return updated

    def get_zone_state(self, zone_id: str) -> ZoneState:
        """
        Return the immutable history for a zone.

        Contract:
            Preconditions: zone_id is a string identifying a stored zone.
            Postconditions: The lookup leaves the repository unchanged.
                Later appends do not alter the returned state.
            Returns: The ZoneState stored for zone_id at the time of lookup.
            Raises: TypeError if zone_id is not a string. ValueError if the
                zone is absent.
        """
        if not isinstance(zone_id, str):
            raise TypeError("zone_id must be text")
        with self._lock:
            if zone_id not in self._states:
                raise ValueError(f"unknown zone: {zone_id!r}")
            return self._states[zone_id]

    def snapshot(self) -> SystemGrid:
        """
        Return a consistent, deterministically ordered snapshot.

        Contract:
            Preconditions: The repository contains valid per-zone histories.
            Postconditions: The snapshot leaves the repository unchanged
                and is unaffected by later appends.
            Returns: A new SystemGrid containing all histories captured under
                the repository lock, sorted by zone ID. An empty repository
                yields an empty grid.
            Raises: AssertionError if a representation invariant check fails
                while constructing the grid.
        """
        with self._lock:
            return SystemGrid(
                self._states[zone_id] for zone_id in sorted(self._states)
            )


class ZoneTelemetryEngine:
    """Evaluate the policy AST as telemetry records arrive, then store results."""

    def __init__(
        self,
        policy_source: str,
        repository: TelemetryRepository | None = None,
    ):
        self._rules = compile_zone_policy(policy_source)
        if repository is not None and not isinstance(repository, TelemetryRepository):
            raise TypeError("repository must be a TelemetryRepository")
        self._repository = repository if repository is not None else TelemetryRepository()

    def process(self, record: TelemetryRecord) -> ZoneEvaluation:
        """
        Evaluate one live record and atomically publish its result.

        Contract:
            Preconditions: record is a valid TelemetryRecord whose sequence
                exceeds the last stored sequence for its zone at append time,
                if one exists.
            Postconditions: The evaluation is appended to the zone's history
                even when the record violates policy rules.
            Returns: The stored ZoneEvaluation with violations in policy order.
            Raises: TypeError if record is not a TelemetryRecord. ValueError
                if its sequence does not exceed the last stored sequence.
                Exceptions from rule evaluation or the repository propagate.
        """
        if not isinstance(record, TelemetryRecord):
            raise TypeError("record must be a TelemetryRecord")
        evaluation = _evaluate_record(record, self._rules)
        self._repository.append(evaluation)
        return evaluation

    def consume(
        self,
        zone_id: str,
        stream: Iterable[TelemetryRecord],
    ) -> tuple[ZoneEvaluation, ...]:
        """
        Consume one zone stream in order.

        Contract:
            Preconditions: zone_id is a nonblank string. stream yields valid
                TelemetryRecord values for that zone in strictly increasing
                sequence order. Each sequence must exceed the last stored
                sequence at the time of its append, if one exists.
            Postconditions: Each evaluation is appended as its record is
                processed. If consumption fails partway through, earlier
                successful appends remain stored.
            Returns: A tuple of this call's evaluations in stream order,
                empty if the stream yields no records.
            Raises: TypeError for a non-string zone_id, a non-iterable stream,
                or a non-TelemetryRecord item. ValueError for a blank zone_id,
                a record for another zone, or a sequence that does not exceed
                the last stored sequence. Exceptions from the stream or from
                processing a record propagate.
        """
        if not isinstance(zone_id, str):
            raise TypeError("zone_id must be text")
        if not zone_id.strip():
            raise ValueError("zone_id must be nonblank")
        evaluations = []
        for record in stream:
            if not isinstance(record, TelemetryRecord):
                raise TypeError("stream must yield TelemetryRecord values")
            if record.zone_id != zone_id:
                raise ValueError(
                    f"record belongs to zone {record.zone_id!r}, not {zone_id!r}"
                )
            evaluations.append(self.process(record))
        return tuple(evaluations)

    def snapshot(self) -> SystemGrid:
        """
        Return a consistent snapshot of the engine's telemetry repository.

        Contract:
            Preconditions: The repository contains valid per-zone histories.
            Postconditions: Taking the snapshot leaves the engine and
                repository unchanged. Later appends do not alter the grid.
            Returns: A new SystemGrid of all stored histories sorted by zone
                ID, including histories published through a shared repository.
            Raises: Exceptions from the repository snapshot propagate,
                including AssertionError if an invariant check fails.
        """
        return self._repository.snapshot()


def simulate_telemetry_stream(
    zone_id: str,
    readings: Iterable[tuple[int, int, int]],
) -> Iterator[TelemetryRecord]:
    """
    Lazily turn (temperature, occupancy, capacity) readings into records.

    Contract:
        Preconditions: zone_id is nonblank and readings yields integer triples.
        Postconditions: each reading is consumed once and receives its stream
            position as sequence number.
        Returns: A lazy iterator of immutable TelemetryRecord values.
        Raises: TypeError or ValueError for an invalid zone ID or reading.
    """
    if not isinstance(zone_id, str):
        raise TypeError("zone_id must be text")
    if not zone_id.strip():
        raise ValueError("zone_id must be nonblank")

    def generate() -> Iterator[TelemetryRecord]:
        for sequence, reading in enumerate(readings):
            if not isinstance(reading, (tuple, list)) or len(reading) != 3:
                raise ValueError("each reading must contain temperature, occupancy, and capacity")
            temperature_c, occupancy, capacity = reading
            yield TelemetryRecord(zone_id, sequence, temperature_c, occupancy, capacity)

    return generate()


def run_zone_simulation(
    streams: Mapping[str, Iterable[TelemetryRecord]],
    policy_source: str,
    max_workers: int | None = None,
) -> SystemGrid:
    """
    Evaluate zone streams concurrently and return a deterministic grid.

    Contract:
        Preconditions: streams maps nonblank zone IDs to telemetry iterables;
            policy_source is valid zone policy text; max_workers is positive
            or None.
        Postconditions: every stream is consumed once; output zones are sorted
            by ID and each zone's records retain stream order.
        Returns: A new SystemGrid containing all worker results.
        Raises: TypeError or ValueError for invalid arguments. Policy and
            stream exceptions propagate; worker errors are not suppressed.
    """
    if not isinstance(streams, Mapping):
        raise TypeError("streams must be a mapping of zone IDs to iterables")
    if max_workers is not None and (type(max_workers) is not int or max_workers < 1):
        raise ValueError("max_workers must be a positive integer or None")

    engine = ZoneTelemetryEngine(policy_source)
    entries = tuple(streams.items())
    for zone_id, stream in entries:
        if not isinstance(zone_id, str):
            raise TypeError("stream zone IDs must be text")
        if not zone_id.strip():
            raise ValueError("stream zone IDs must be nonblank")
        if not isinstance(stream, Iterable):
            raise TypeError(f"stream for {zone_id!r} must be iterable")

    if not entries:
        return SystemGrid()

    ordered_entries = sorted(entries, key=lambda entry: entry[0])
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = tuple(
            executor.submit(engine.consume, zone_id, stream)
            for zone_id, stream in ordered_entries
        )
        for future in futures:
            future.result()
    return engine.snapshot()
