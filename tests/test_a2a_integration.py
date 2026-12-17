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
    assert result["questions"] == [question]
    assert requests[0]["response_format"] == {"type": "json_object"}


def test_quiz_provider_failure_returns_error_without_marks(serve, hosted_api):
    question = {"question": "q?", "expected_answer": "a", "difficulty": "easy"}
    hosted_api([
        {"questions": [question, {**question, "question": "q2?"}]},
        {"score": 1, "correct": True, "feedback": "Correct."},
        httpx.Response(401, json={"error": {"message": "Denied"}}),
    ])
    url = serve(quiz_service.create_quiz_server())
    result = a2a_client.delegate_quiz_task("Closures", "x", ["a", "a"], quiz_service_url=url)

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
    result = a2a_client.delegate_quiz_task("Closures", "x", ["a"], quiz_service_url=url)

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
