"""Real client against real in-process A2A servers. Only the model calls are stubbed."""

import socket
import threading
import time

import pytest
import httpx
import uvicorn

from a2a_services import a2a_client, quiz_service
from crewai_agent import study_buddy


@pytest.fixture
def serve():
    running = []

    def start(app):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="critical"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.time() + 5
        while not server.started:
            assert time.time() < deadline, "server did not start"
            time.sleep(0.01)
        running.append((server, thread))
        return f"http://127.0.0.1:{port}"

    yield start
    for server, thread in running:
        server.should_exit = True
        thread.join(timeout=5)


def test_quiz_round_trip(serve, hosted_api):
    question = {"question": "q?", "expected_answer": "a", "difficulty": "easy"}
    requests = hosted_api([{"questions": [question]}])
    url = serve(quiz_service.create_quiz_server())
    result = a2a_client.delegate_quiz_task("Closures", "x", quiz_service_url=url)
    assert result["status"] == "questions_ready"
    assert result["topic"] == "Closures"
    assert result["quiz_id"]
    assert result["questions"] == [question]
    assert requests[0]["response_format"] == {"type": "json_object"}


def test_quiz_grades_original_questions_across_requests(serve, monkeypatch):
    first = {"question": "What is 1 + 1?", "expected_answer": "2"}
    unrelated = {"question": "What is 1 + 2?", "expected_answer": "3"}
    generated = iter([[first], [unrelated]])
    graded = []
    monkeypatch.setattr(quiz_service, "generate_questions", lambda *_: next(generated))

    def grade(question, expected, answer):
        graded.append((question, expected, answer))
        return {"score": int(expected == answer), "correct": expected == answer}

    monkeypatch.setattr(quiz_service, "grade_answer", grade)
    url = serve(quiz_service.create_quiz_server())
    quiz = a2a_client.delegate_quiz_task("Arithmetic", "", quiz_service_url=url)
    result = a2a_client.delegate_quiz_task(
        "Arithmetic", "", ["2"], quiz_service_url=url, quiz_id=quiz["quiz_id"]
    )

    assert graded == [(first["question"], first["expected_answer"], "2")]
    assert result["questions"] == [first]
    assert result["quiz_id"] == quiz["quiz_id"]
    assert result["score"] == 1
    assert next(generated) == [unrelated]


def test_quiz_sessions_keep_separate_questions_for_the_same_topic(serve, hosted_api):
    first = {"question": "What is 1 + 1?", "expected_answer": "2", "difficulty": "easy"}
    second = {**first, "question": "What is 1 + 2?", "expected_answer": "3"}
    grade = {"score": 1, "correct": True, "feedback": "Correct."}
    requests = hosted_api([{"questions": [first]}, {"questions": [second]}, grade, grade])
    url = serve(quiz_service.create_quiz_server())

    first_quiz = a2a_client.delegate_quiz_task("Arithmetic", "", quiz_service_url=url)
    second_quiz = a2a_client.delegate_quiz_task("Arithmetic", "", quiz_service_url=url)
    assert first_quiz["quiz_id"] != second_quiz["quiz_id"]
    for quiz, question in [(second_quiz, second), (first_quiz, first)]:
        result = a2a_client.delegate_quiz_task(
            "Arithmetic", "", [question["expected_answer"]],
            quiz_service_url=url, quiz_id=quiz["quiz_id"],
        )
        assert result["status"] == "graded"
        assert result["graded_questions"][0]["question"] == question["question"]
    assert len(requests) == 4


def test_quiz_rejects_invalid_submissions_without_model_calls(serve, hosted_api, monkeypatch):
    question = {"question": "q?", "expected_answer": "a", "difficulty": "easy"}
    requests = hosted_api([{"questions": [question]}])
    current_time = 100
    monkeypatch.setattr(quiz_service, "monotonic", lambda: current_time)
    url = serve(quiz_service.create_quiz_server())
    quiz = a2a_client.delegate_quiz_task("Closures", "", quiz_service_url=url)
    quiz_id = quiz["quiz_id"]

    for supplied_id, answers, expected_error in [
        (None, ["a"], "valid quiz_id"),
        (42, ["a"], "valid quiz_id"),
        ("unknown", ["a"], "unknown or expired"),
        (quiz_id, [42], "list of strings"),
        (quiz_id, [], "at least one answer"),
        (quiz_id, ["a", "extra"], "more answers than available"),
    ]:
        result = a2a_client.delegate_quiz_task(
            "Closures", "", answers, quiz_service_url=url, quiz_id=supplied_id,
        )
        assert result["status"] == "error"
        assert expected_error in result["error"]
        assert "score" not in result

    current_time += quiz_service._QUIZ_TTL_SECONDS
    expired = a2a_client.delegate_quiz_task(
        "Closures", "", ["a"], quiz_service_url=url, quiz_id=quiz_id
    )
    assert expired["status"] == "error"
    assert "unknown or expired" in expired["error"]
    assert len(requests) == 1


def test_quiz_evicts_oldest_question_set_at_capacity(serve, hosted_api, monkeypatch):
    question = {"question": "q?", "expected_answer": "a", "difficulty": "easy"}
    requests = hosted_api([{"questions": [question]}, {"questions": [question]}])
    monkeypatch.setattr(quiz_service, "_MAX_QUIZ_SETS", 1)
    url = serve(quiz_service.create_quiz_server())
    old = a2a_client.delegate_quiz_task("Old", "", quiz_service_url=url)
    new = a2a_client.delegate_quiz_task("New", "", quiz_service_url=url)

    result = a2a_client.delegate_quiz_task(
        "Old", "", ["a"], quiz_service_url=url, quiz_id=old["quiz_id"]
    )
    assert new["status"] == "questions_ready"
    assert result["status"] == "error"
    assert "unknown or expired" in result["error"]
    assert len(requests) == 2


def test_quiz_provider_failure_returns_error_without_marks(serve, hosted_api):
    question = {"question": "q?", "expected_answer": "a", "difficulty": "easy"}
    hosted_api([
        {"questions": [question, {**question, "question": "q2?"}]},
        {"score": 1, "correct": True, "feedback": "Correct."},
        httpx.Response(401, json={"error": {"message": "Denied"}}),
    ])
    url = serve(quiz_service.create_quiz_server())
    quiz = a2a_client.delegate_quiz_task("Closures", "x", quiz_service_url=url)
    result = a2a_client.delegate_quiz_task(
        "Closures", "x", ["a", "a"], quiz_service_url=url, quiz_id=quiz["quiz_id"]
    )

    assert result["status"] == "error"
    assert "unavailable" in result["error"]
    assert "score" not in result
    assert "graded_questions" not in result


def test_quiz_partial_submission_averages_only_graded_answers(serve, hosted_api):
    question = {"question": "q?", "expected_answer": "a", "difficulty": "easy"}
    hosted_api([
        {"questions": [question, {**question, "question": "q2?"}]},
        {"score": 1, "correct": True, "feedback": "Correct."},
    ])
    url = serve(quiz_service.create_quiz_server())
    quiz = a2a_client.delegate_quiz_task("Closures", "x", quiz_service_url=url)
    result = a2a_client.delegate_quiz_task(
        "Closures", "x", ["a"], quiz_service_url=url, quiz_id=quiz["quiz_id"]
    )

    assert result["status"] == "graded"
    assert result["score"] == 1
    assert len(result["graded_questions"]) == 1


def test_study_buddy_round_trip(serve, hosted_api):
    requests = hosted_api(["try an analogy"])
    url = serve(study_buddy.create_study_buddy_server())
    result = a2a_client.request_study_assistance("Closures", "x", ["scope"], study_buddy_url=url)
    assert result["status"] == "complete"
    assert result["assistance"] == "try an analogy"
    assert requests[0]["tools"][0]["function"]["name"] == "topic_analyser"
