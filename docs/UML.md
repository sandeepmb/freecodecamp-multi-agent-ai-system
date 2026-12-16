# UML diagrams

For finite-state and policy-DFA models of the workflow and rule engine, see
[Formal models](FORMAL_MODELS.md).

## Domain model

```mermaid
classDiagram
    class Topic {
        <<immutable>>
        +str title
        +str description
        +int estimated_minutes
        +tuple prerequisites
        +str status
    }
    class StudyRoadmap {
        <<immutable>>
        +str goal
        +int total_weeks
        +int weekly_hours
        +with_topic_status(index, status) StudyRoadmap
    }
    class QuizQuestion {
        <<immutable>>
        +str question
        +str expected_answer
        +float score
    }
    class QuizResult {
        <<immutable>>
        +str topic
        +float score
        +tuple weak_areas
        +passed() bool
    }
    class RoadmapGraph {
        <<ADT>>
        +titles() tuple
        +learning_path(title) tuple
    }
    class QuizHistory {
        <<ADT>>
        +add(result) QuizHistory
        +average_score() float
        +weak_areas() tuple
    }
    StudyRoadmap "1" *-- "0..*" Topic
    QuizResult "1" *-- "0..*" QuizQuestion
    RoadmapGraph ..> Topic : built from
    QuizHistory ..> QuizResult : built from
```

## Concurrent zone simulation

```mermaid
classDiagram
    class TelemetryRecord {
        <<immutable>>
        +str zone_id
        +int sequence
        +int temperature_c
        +int occupancy
        +int capacity
    }
    class ZoneEvaluation {
        <<immutable>>
        +TelemetryRecord record
        +tuple violations
    }
    class ZoneState {
        <<ADT>>
        -str _zone_id
        -tuple _evaluations
        +evaluations() tuple
        +with_evaluation(evaluation) ZoneState
    }
    class SystemGrid {
        <<ADT>>
        -tuple _states
        +zone_ids() tuple
        +get_zone_state(zone_id) ZoneState
        +with_zone_state(state) SystemGrid
    }
    class ZoneAgentWorker {
        -str _zone_id
        -tuple _rules
        +run(stream) ZoneState
    }
    class ZoneTelemetryEngine {
        -tuple _rules
        -TelemetryRepository _repository
        +process(record) ZoneEvaluation
        +consume(zone_id, stream) tuple
        +snapshot() SystemGrid
    }
    class TelemetryRepository {
        -dict _states
        -RLock _lock
        +append(evaluation) ZoneState
        +get_zone_state(zone_id) ZoneState
        +snapshot() SystemGrid
    }
    class Rule {
        <<immutable>>
        +str field
        +str op
        +value
        +int line
    }
    ZoneState "1" *-- "0..*" ZoneEvaluation
    ZoneEvaluation *-- TelemetryRecord
    SystemGrid "1" *-- "0..*" ZoneState
    ZoneAgentWorker ..> Rule : evaluates
    ZoneAgentWorker ..> ZoneState : produces
    ZoneTelemetryEngine ..> Rule : evaluates
    ZoneTelemetryEngine --> TelemetryRepository : publishes to
    TelemetryRepository *-- ZoneState : stores
```

```mermaid
sequenceDiagram
    participant Caller
    participant Pool as ThreadPoolExecutor
    participant Engine as ZoneTelemetryEngine
    participant Repo as TelemetryRepository
    Caller->>Pool: submit one consume task per zone
    par north stream
        Pool->>Engine: consume("north", stream)
        loop each record
            Engine->>Engine: evaluate compiled rules
            Engine->>Repo: append(evaluation)
            Repo->>Repo: lock, check sequence, replace state
            Repo-->>Engine: updated ZoneState
        end
    and
        Pool->>Engine: consume("south", stream)
        loop each record
            Engine->>Engine: evaluate compiled rules
            Engine->>Repo: append(evaluation)
            Repo->>Repo: lock, check sequence, replace state
            Repo-->>Engine: updated ZoneState
        end
    end
    Pool-->>Caller: tasks complete
    Caller->>Engine: snapshot()
    Engine->>Repo: snapshot()
    Repo-->>Engine: sorted SystemGrid
    Engine-->>Caller: immutable snapshot
```

## Policy language

```mermaid
classDiagram
    class PolicyAST {
        <<immutable>>
        +tuple rules
        +tuple errors
        +render() str
    }
    class Rule {
        <<immutable>>
        +str field
        +str op
        +value
        +int line
    }
    PolicyAST "1" *-- "0..*" Rule
    RoadmapPolicyVisitor <|-- _BuildRules
    ErrorListener <|-- _Errors
    _BuildRules ..> Rule : creates
    _Errors ..> PolicyAST : supplies errors
```

## Agents and command hierarchy

Agents are functions that take the state and return a partial update.

```mermaid
classDiagram
    class AgentState {
        <<TypedDict>>
        messages
        roadmap
        quiz_results
        weak_areas
        current_topic_index
        error
    }
    class curriculum_planner_node {
        <<agent>>
    }
    class human_approval_node {
        <<agent>>
    }
    class explainer_node {
        <<agent>>
    }
    class quiz_generator_node {
        <<agent>>
    }
    class progress_coach_node {
        <<agent>>
    }
    class AgentExecutor {
        <<command>>
        +execute(context, event_queue)
        +cancel(context, event_queue)
    }
    AgentExecutor <|-- QuizAgentExecutor
    AgentExecutor <|-- StudyBuddyExecutor
    curriculum_planner_node ..> AgentState
    human_approval_node ..> AgentState
    explainer_node ..> AgentState
    quiz_generator_node ..> AgentState
    progress_coach_node ..> AgentState
    progress_coach_node ..> StudyBuddyExecutor : A2A request
```

## Session flow

```mermaid
flowchart TD
    S([start]) --> P[curriculum_planner]
    P -->|error| E([end])
    P --> H{human_approval}
    H -->|rejected| P
    H -->|approved| X[explainer]
    X --> Q[quiz_generator]
    Q --> C[progress_coach]
    C -->|topics left| X
    C -->|done| E
```
