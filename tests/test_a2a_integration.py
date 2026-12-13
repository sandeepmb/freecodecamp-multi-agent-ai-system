"""Real client against real in-process A2A servers. Only the model calls are stubbed."""

import socket
import threading
import time
from types import SimpleNamespace

import pytest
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


def test_quiz_round_trip(serve, monkeypatch):
    question = {"question": "q?", "expected_answer": "a", "difficulty": "easy"}
    monkeypatch.setattr(quiz_service, "generate_questions", lambda *a: [question])
    url = serve(quiz_service.create_quiz_server())
    result = a2a_client.delegate_quiz_task("Closures", "x", quiz_service_url=url)
    assert result["status"] == "questions_ready"
    assert result["topic"] == "Closures"
    assert result["questions"] == [question]


def test_study_buddy_round_trip(serve, monkeypatch):
    crew = SimpleNamespace(kickoff=lambda: SimpleNamespace(raw="try an analogy"))
    monkeypatch.setattr(study_buddy, "build_study_buddy_crew", lambda *a: crew)
    url = serve(study_buddy.create_study_buddy_server())
    result = a2a_client.request_study_assistance("Closures", "x", ["scope"], study_buddy_url=url)
    assert result["status"] == "complete"
    assert result["assistance"] == "try an analogy"
