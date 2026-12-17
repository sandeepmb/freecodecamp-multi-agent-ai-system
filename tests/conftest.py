"""
tests/conftest.py

Shared pytest configuration, fixtures, and markers.

Defines two test markers:
  @pytest.mark.unit , fast, no external deps (default)
  @pytest.mark.eval , opt-in, requires a hosted LLM, LLM-as-judge

Run only unit tests (fast, development):
  pytest tests/ -m "not eval" -v

Run only eval tests (slow, before releases):
  pytest tests/test_eval.py -m eval -v -s

Run all tests, including live evaluations:
  pytest tests/ -m "eval or not eval" -v
"""

import json
import sys
from pathlib import Path

import httpx
import pytest

# Ensure src/ is on path for all tests
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def pytest_configure(config):
    """Register custom markers so pytest doesn't warn about unknown marks."""
    config.addinivalue_line(
        "markers",
        "eval: marks opt-in evaluation tests using the configured hosted LLM"
    )
    config.addinivalue_line(
        "markers",
        "unit: marks tests as fast unit tests with no external dependencies"
    )


@pytest.fixture
def sample_roadmap():
    """
    A minimal StudyRoadmap for use in tests.
    Avoids repeating roadmap construction across test files.
    """
    from graph.state import StudyRoadmap, Topic
    return StudyRoadmap(
        goal="Learn Python closures",
        total_weeks=2,
        topics=[
            Topic(
                title="Closures Explained",
                description="Understand how closures capture enclosing scope variables",
                estimated_minutes=60,
            ),
            Topic(
                title="Practical Closure Patterns",
                description="Apply closures to real problems: factories, memoisation",
                estimated_minutes=45,
                prerequisites=["Closures Explained"],
            ),
        ],
    )


@pytest.fixture
def sample_state(sample_roadmap):
    """
    A minimal AgentState dict for use in tests.
    Has a roadmap, session ID, and all required fields populated.
    """
    from graph.state import initial_state
    state = initial_state("Learn Python closures", "test-session-001")
    state["roadmap"] = sample_roadmap
    state["current_topic_index"] = 0
    return state


@pytest.fixture
def hosted_api(monkeypatch, tmp_path):
    from llm import config

    endpoint = "https://gateway.example/v1"
    key = "dummy-integration-key"
    original_send = httpx.HTTPTransport.handle_request
    monkeypatch.setattr(config, "_ENV_FILE", tmp_path / "hosted.env")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")

    def install(replies, provider="openai_compatible"):
        native = provider == "gemini"
        model = "gemini-3.5-flash-lite" if native else "vendor/model"
        model_host = "generativelanguage.googleapis.com" if native else "gateway.example"
        monkeypatch.setenv("LLM_PROVIDER", provider)
        monkeypatch.setenv("LLM_MODEL", model)
        monkeypatch.setenv("LLM_API_KEY", key)
        monkeypatch.setenv("LLM_BASE_URL", "" if native else endpoint)
        responses = iter(replies)
        requests = []

        def send(transport, request):
            if request.url.host != model_host:
                assert request.url.host in {"127.0.0.1", "localhost"}, "Unexpected external HTTP request"
                return original_send(transport, request)
            payload = json.loads(request.content)
            requests.append(payload)
            reply = next(responses)
            if isinstance(reply, httpx.Response):
                return reply
            text = json.dumps(reply) if isinstance(reply, dict) else reply
            if native:
                assert request.url.path.endswith(f"/models/{model}:generateContent")
                assert request.headers["x-goog-api-key"] == key
                return httpx.Response(200, json={"modelVersion": model, "candidates": [{
                    "content": {"role": "model", "parts": [{"text": text}]},
                    "finishReason": "STOP",
                }]})
            assert request.url == f"{endpoint}/chat/completions"
            assert request.headers["authorization"] == f"Bearer {key}"
            assert payload["model"] == model
            return httpx.Response(200, json={
                "id": "mocked-inference", "object": "chat.completion", "created": 1, "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": "stop"}],
            })

        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
        return requests

    return install


@pytest.fixture
def closures_note_content():
    """
    The content of the closures.md sample note.
    Used as retrieval context in faithfulness tests.
    """
    notes_path = Path(__file__).parent.parent / "study_materials/sample_notes/closures.md"
    if notes_path.exists():
        return notes_path.read_text(encoding="utf-8")
    # Fallback if file doesn't exist
    return """
# Python Closures

A closure is a nested function that remembers variables from its enclosing scope.

Three requirements:
1. A nested (inner) function
2. The inner function refers to a variable from the enclosing scope
3. The enclosing function returns the inner function

Example:
def make_counter(start=0):
    count = start
    def increment():
        nonlocal count
        count += 1
        return count
    return increment
"""
