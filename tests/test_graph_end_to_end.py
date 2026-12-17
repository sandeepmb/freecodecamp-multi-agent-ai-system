"""The real compiled graph with SQLite checkpoints. Only the model calls are stubbed."""

from langchain_core.messages import AIMessage
from langgraph.types import Command

from agents import curriculum_planner, explainer, progress_coach, quiz_generator
from graph.state import QuizResult, StudyRoadmap, Topic, initial_state


def test_session_with_immutable_state(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    from graph import workflow

    roadmap = StudyRoadmap("g", 1, [Topic("A", "d", 30), Topic("B", "d", 30, ["A"])])
    scores = iter([0.9, 0.2])

    class Fake:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            return AIMessage(content="explanation")

    monkeypatch.setattr(curriculum_planner, "build_planner_llm", lambda: Fake())
    monkeypatch.setattr(curriculum_planner, "parse_roadmap_json", lambda _: roadmap)
    monkeypatch.setattr(explainer, "create_chat_client", lambda **_: Fake())
    monkeypatch.setattr(quiz_generator, "run_quiz",
                        lambda title, _: QuizResult(title, [], next(scores), [f"weak {title}"]))
    monkeypatch.setattr(progress_coach, "get_coaching_message",
                        lambda *_: {"summary": "s", "encouragement": "e"})
    monkeypatch.setattr(progress_coach, "try_study_buddy_assistance", lambda **_: None)

    graph = workflow.build_graph(db_path=str(tmp_path / "c.db"))
    config = {"configurable": {"thread_id": "t"}}
    assert "__interrupt__" in graph.invoke(initial_state("g", "t"), config)
    final = graph.invoke(Command(resume="yes"), config)

    assert [t.status for t in final["roadmap"].topics] == ["completed", "needs_review"]
    assert final["roadmap"].topics[1].prerequisites == ("A",)
    assert final["weak_areas"] == ["weak A", "weak B"]
    out = capsys.readouterr().out
    assert "Review in this order: A -> B" in out
    assert "Overall average: 55%" in out
    assert roadmap.topics[0].status == "pending"
