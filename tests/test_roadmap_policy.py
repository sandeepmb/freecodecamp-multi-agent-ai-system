import json
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from agents.curriculum_planner import parse_roadmap_json
from graph.state import initial_state
from graph.workflow import build_graph
from sc_rules.policy import compile_policy, validate_roadmap


def sample():
    return {"goal": "Learn Python", "total_weeks": 1, "weekly_hours": 3, "topics": [
        {"title": "Functions", "description": "Define a function", "estimated_minutes": 30},
        {"title": "Closures", "description": "Capture a variable", "estimated_minutes": 120,
         "prerequisites": ["Functions"]},
    ]}


@pytest.mark.parametrize("where,key,value,field", [
    ("plan", "goal", " ", "plan.has_goal"),
    ("plan", "total_weeks", 0, "plan.weeks"),
    ("plan", "total_weeks", 13, "plan.weeks"),
    ("plan", "weekly_hours", 2, "plan.weekly_hours"),
    ("plan", "weekly_hours", 11, "plan.weekly_hours"),
    ("plan", "topics", [], "plan.topic_count"),
    ("topic", "title", " ", "topic.has_title"),
    ("topic", "description", None, "topic.has_description"),
    ("topic", "estimated_minutes", 29, "topic.minutes"),
    ("topic", "estimated_minutes", 121, "topic.minutes"),
    ("topic", "status", "completed", "topic.status"),
    ("topic", "title", "Functions", "topic.unique_title"),
    ("topic", "prerequisites", ["Closures"], "topic.prerequisites_earlier"),
    ("topic", "prerequisites", "Functions", "topic.prerequisites_earlier"),
])
def test_blocks_invalid_roadmaps(where, key, value, field):
    data = sample()
    target = data if where == "plan" else data["topics"][1]
    target[key] = value
    with pytest.raises(ValueError, match=field):
        parse_roadmap_json(json.dumps(data))


@pytest.mark.parametrize("weeks,hours", [(1, 3), (12, 10)])
def test_accepts_limits_and_earlier_prerequisite(weeks, hours):
    data = dict(sample(), total_weeks=weeks, weekly_hours=hours)
    plan = parse_roadmap_json(json.dumps(data))
    assert plan.topics[1].prerequisites == ("Functions",)


@pytest.mark.parametrize("source", ["", "require plan.weeks >= ;", "require plan.weeks == true;",
                                    "require topic.status >= 1;", "require plan.missing == 1;",
                                    "require plan.weeks >= 1; @"])
def test_rejects_invalid_policy_with_location(source):
    with pytest.raises(ValueError, match="line 1"):
        compile_policy(source)


def test_changed_policy_changes_decision():
    plan = parse_roadmap_json(json.dumps(sample()))
    with pytest.raises(ValueError, match="topic.minutes"):
        validate_roadmap(plan, compile_policy("require topic.minutes <= 60;"))


@pytest.mark.parametrize("minutes,prerequisites,expected_error", [
    (120, ["Functions"], None),
    (121, ["Functions"], "Topic 2: requires topic.minutes <= 120"),
    (120, ["Missing"], "prerequisites_earlier"),
])
def test_planner_graph_stops_or_requests_approval(
    tmp_path, minutes, prerequisites, expected_error
):
    data = sample()
    data["topics"][1]["estimated_minutes"] = minutes
    data["topics"][1]["prerequisites"] = prerequisites
    graph = build_graph(str(tmp_path / "test.db"))
    with patch("agents.curriculum_planner.create_chat_client") as model:
        model.return_value.invoke.return_value = AIMessage(
            content=[{"type": "text", "text": json.dumps(data)}]
        )
        result = graph.invoke(initial_state(data["goal"], "test"),
                              config={"configurable": {"thread_id": "test"}})
        model.assert_called_once_with(json_mode=True, temperature=0.1)
    if expected_error:
        assert expected_error in result["error"]
        assert not result.get("__interrupt__")
        assert result["roadmap"] is None
    else:
        assert result["error"] is None
        assert result["__interrupt__"][0].value["type"] == "roadmap_approval"
        assert result["roadmap"].topics[1].estimated_minutes == 120


def test_approved_plan_reaches_quiz_and_coach(tmp_path):
    data = sample()
    data["topics"] = data["topics"][:1]
    graph = build_graph(str(tmp_path / "study.db"))
    config = {"configurable": {"thread_id": "study"}}
    with patch("agents.curriculum_planner.build_planner_llm") as planner:
        planner.return_value.invoke.return_value = AIMessage(content=json.dumps(data))
        graph.invoke(initial_state(data["goal"], "study"), config=config)

    with (
        patch("agents.explainer.create_chat_client") as explainer,
        patch("agents.quiz_generator.create_chat_client") as quiz,
        patch("agents.progress_coach.create_chat_client") as coach,
        patch("builtins.input", return_value="A reusable block of code"),
    ):
        explainer.return_value.bind_tools.return_value.invoke.return_value = AIMessage(
            content="A function defines reusable code.")
        quiz.return_value.invoke.side_effect = [
            AIMessage(content=json.dumps({"questions": [
                {"question": "What is a function?", "expected_answer": "Reusable code"}]})),
            AIMessage(content=json.dumps({"score": 1, "correct": True, "feedback": "Correct"})),
        ]
        coach.return_value.invoke.return_value = AIMessage(content=[{
            "type": "text",
            "text": json.dumps({"summary": "You understand functions.", "encouragement": "Keep practising."}),
        }])
        result = graph.invoke(Command(resume="yes"), config=config)
    assert result["error"] is None
    assert result["current_topic_index"] == 1
    assert len(result["quiz_results"]) == 1
    assert quiz.return_value.invoke.call_count == 2
    coach.return_value.invoke.assert_called_once()
    coach.assert_called_once_with(json_mode=True, temperature=0.4)
