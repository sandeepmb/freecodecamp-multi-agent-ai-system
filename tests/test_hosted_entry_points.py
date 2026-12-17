"""CLI and Streamlit workflows with real adapters and mocked provider HTTP."""

from pathlib import Path
import re


_GOAL = "Learn closures"
_PLAN = {
    "goal": _GOAL,
    "total_weeks": 1,
    "weekly_hours": 3,
    "topics": [{
        "title": "Python closures",
        "description": "Captured variables",
        "estimated_minutes": 30,
    }],
}
_EXPLANATION = "Closures capture enclosing variables."
_QUESTION = {"question": "What does a closure capture?", "expected_answer": "Variables", "difficulty": "easy"}
_GRADE = {"correct": True, "score": 1.0, "feedback": "Correct.", "missing_concept": ""}
_COACHING = {"summary": "You understood scope.", "encouragement": "Keep practising."}
_STREAMLIT_APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def test_cli_study_session_uses_hosted_client(hosted_api, monkeypatch, tmp_path, capsys):
    import main
    from graph.workflow import build_graph

    requests = hosted_api([_PLAN, _EXPLANATION, {"questions": [_QUESTION]}, _GRADE, _COACHING])
    answers = iter(["yes", "Variables"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr(main, "graph", build_graph(str(tmp_path / "cli.db")))

    main.run_session(_GOAL)

    output = capsys.readouterr().out
    assert len(requests) == 5
    assert "Overall average: 100%" in output
    assert _COACHING["summary"] in output


def test_cli_invalid_grade_does_not_record_a_quiz(hosted_api, monkeypatch, tmp_path, capsys):
    import main
    from graph.workflow import build_graph

    requests = hosted_api([_PLAN, _EXPLANATION, {"questions": [_QUESTION]}, {}])
    answers = iter(["yes", "Variables"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    graph = build_graph(str(tmp_path / "ungraded.db"))
    monkeypatch.setattr(main, "graph", graph)

    main.run_session(_GOAL)

    output = capsys.readouterr().out
    assert "The quiz was not recorded" in output
    thread_id = re.search(r"Session ID: (\S+)", output).group(1)
    state = graph.get_state({"configurable": {"thread_id": thread_id}}).values
    assert not state["quiz_results"]
    assert state["current_topic_index"] == 0
    assert len(requests) == 4


def test_streamlit_renders_native_explanation_and_uses_it_for_the_quiz(
    hosted_api, monkeypatch, tmp_path,
):
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(tmp_path)
    requests = hosted_api([_PLAN, _EXPLANATION, {"questions": [_QUESTION]}, {}, _GRADE], provider="gemini")
    app = AppTest.from_file(str(_STREAMLIT_APP)).run()
    app.text_input[0].set_value(_GOAL)
    app.button[0].click().run()
    assert app.session_state.screen == "ROADMAP_APPROVAL"

    app.button[0].click().run()

    assert not app.exception
    assert app.session_state.explanation == _EXPLANATION
    assert app.session_state.quiz_questions == [_QUESTION]
    assert _EXPLANATION in requests[-1]["contents"][0]["parts"][0]["text"]

    app.button[0].click().run()
    app.text_area[0].set_value("Variables")
    app.button[0].click().run()
    assert not app.exception
    assert "valid grade" in app.error[0].value
    assert app.session_state.current_question_idx == 0
    assert not app.session_state.graded_answers

    app.button[0].click().run()
    assert not app.exception
    assert app.session_state.current_question_idx == 1
    assert app.session_state.graded_answers[0].score == 1.0


def test_streamlit_displays_coaching_after_explaining_the_next_topic(
    hosted_api, monkeypatch, tmp_path,
):
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(tmp_path)
    next_topic = {
        "title": "Decorator basics",
        "description": "Wrapping functions",
        "estimated_minutes": 30,
        "prerequisites": ["Python closures"],
    }
    next_explanation = "A decorator wraps a callable."
    hosted_api([
        {**_PLAN, "topics": [*_PLAN["topics"], next_topic]},
        _EXPLANATION, {"questions": [_QUESTION]}, _GRADE, _COACHING,
        next_explanation, {"questions": [_QUESTION]},
    ], provider="gemini")
    app = AppTest.from_file(str(_STREAMLIT_APP)).run()
    app.text_input[0].set_value(_GOAL)
    app.button[0].click().run()
    app.button[0].click().run()
    app.button[0].click().run()
    app.text_area[0].set_value("Variables")
    app.button[0].click().run()
    app.button[0].click().run()

    assert not app.exception
    assert app.session_state.screen == "EXPLAINING"
    assert app.session_state.current_topic_index == 1
    assert app.session_state.explanation == next_explanation
    assert app.session_state.coaching_message == _COACHING["summary"]
    assert _COACHING["summary"] in app.info[0].value
