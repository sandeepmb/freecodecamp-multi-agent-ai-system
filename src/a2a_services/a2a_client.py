"""
src/a2a_services/a2a_client.py

Client utilities for calling A2A services.

The Progress Coach uses this to delegate quiz tasks to the
Quiz Generator A2A service instead of calling it directly.

Why a separate client module?
  Keeps the HTTP/protocol details out of agent code.
  The Progress Coach just calls delegate_quiz_task() and gets
  a result dict back, it doesn't need to know anything about
  JSON-RPC, Agent Cards, or HTTP.
"""

import json
import os
import uuid
import httpx

# Read from env so non-localhost deployments work correctly.
# These are the defaults used when callers don't pass an explicit URL.
QUIZ_SERVICE_URL = os.getenv("QUIZ_SERVICE_URL", "http://localhost:9001")

# How long to wait for the quiz service to respond.
# Quiz generation + grading takes 15-60s depending on model size.
DEFAULT_TIMEOUT = 120.0


def discover_agent(base_url: str) -> dict:
    """
    Fetch an agent's Agent Card to discover its capabilities.

    Args:
        base_url: The agent's base URL (e.g. 'http://localhost:9001')

    Returns:
        The parsed Agent Card dict, or {} if unreachable.

    Contract:
        Preconditions: base_url is the root URL of a service.
        Postconditions: One GET of its Agent Card is attempted.
        Returns: The card as a dict, or {} on any failure.
        Raises: None; failures give {}.
    """
    card_url = f"{base_url.rstrip('/')}/.well-known/agent-card.json"
    try:
        response = httpx.get(card_url, timeout=5.0)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"[A2A Client] Cannot reach {card_url}: {e}")
        return {}


def send_task(
    base_url: str,
    message_text: str,
    task_id: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict:
    """
    Submit a task to an A2A agent and return the result.

    Constructs a JSON-RPC 2.0 message/send request, sends it,
    and extracts the result text from the response envelope.

    Args:
        base_url:     Agent base URL.
        message_text: JSON string payload for the task.
        task_id:      Optional message ID (auto-generated if not provided).
        timeout:      Seconds to wait before giving up.

    Returns:
        Parsed result dict from the agent, or {"error": ...} on failure.

    Contract:
        Preconditions: base_url is a service root URL; message_text is a str; timeout > 0; task_id is None or unique.
        Postconditions: One message/send request is attempted.
        Returns: The decoded reply, or {'error': ...} on any failure.
        Raises: None; failures are returned.
    """
    payload = {
        "jsonrpc": "2.0",
        "id":      1,
        "method":  "message/send",
        "params": {
            "message": {
                "messageId": task_id or str(uuid.uuid4()),
                "role":      "user",
                "parts":     [{"kind": "text", "text": message_text}],
            },
        },
    }

    url = f"{base_url.rstrip('/')}/"
    try:
        response = httpx.post(url, json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()

        # JSON-RPC reports failures in the body, with HTTP status 200
        if "error" in data:
            return {"error": f"A2A task failed: {data['error'].get('message')}"}

        # The services reply with a Message: result.parts[].text
        for part in data.get("result", {}).get("parts", []):
            if part.get("kind") == "text":
                try:
                    return json.loads(part["text"])
                except json.JSONDecodeError:
                    return {"text": part["text"]}

        return {"error": "A2A reply contained no text part"}

    except httpx.TimeoutException:
        return {"error": f"Quiz service timed out after {timeout}s"}
    except httpx.ConnectError:
        return {"error": f"Cannot connect to quiz service at {url}"}
    except Exception as e:
        return {"error": f"A2A task failed: {type(e).__name__}: {e}"}


def delegate_quiz_task(
    topic: str,
    explanation: str,
    answers: list[str] | None = None,
    quiz_service_url: str = QUIZ_SERVICE_URL,
    *,
    quiz_id: str | None = None,
) -> dict:
    """
    High-level helper: delegate a quiz task to the Quiz A2A service.

    This is the function the Progress Coach calls. It handles all the
    A2A protocol details, JSON-RPC envelope, response parsing, errors.

    Args:
        topic:            Topic to quiz on.
        explanation:      The Explainer's output (context for question gen).
        answers:          Answers in the order of the returned questions.
                          Leave empty with no quiz_id to generate questions.
        quiz_service_url: URL of the Quiz A2A service.
        quiz_id:          Identifier returned by question generation, required for grading.

    Returns:
        Result dict with keys:
          status:   "questions_ready" | "graded" | "error"
          topic:    the topic
          quiz_id:  the question-set identifier (always present on success)
          score:    average score (only when graded)
          weak_areas: list of missed concepts (only when graded)
          questions: list of question dicts (always present on success)

    Contract:
        Preconditions: topic and explanation are str; answers is None or a list of str; quiz_service_url is a root URL; a quiz_id must accompany answers.
        Postconditions: The request includes the quiz_id if provided and sends None answers as [].
        Returns: Questions or grades, or {'error': ...}.
        Raises: None.
    """
    payload = {
        "topic":       topic,
        "explanation": explanation,
        "answers":     [] if answers is None else answers,
    }
    if quiz_id is not None:
        payload["quiz_id"] = quiz_id

    return send_task(quiz_service_url, json.dumps(payload))


def is_quiz_service_available(
    quiz_service_url: str = QUIZ_SERVICE_URL,
) -> bool:
    """
    Quick health check: is the quiz service reachable?

    Used by the Progress Coach to decide whether to use A2A or
    fall back to the local quiz generator.

    Returns True if the Agent Card can be fetched, False otherwise.

    Contract:
        Preconditions: quiz_service_url is a root URL.
        Postconditions: Nothing changes.
        Returns: True iff an Agent Card was fetched.
        Raises: None.
    """
    card = discover_agent(quiz_service_url)
    return bool(card)


STUDY_BUDDY_URL = os.getenv("STUDY_BUDDY_URL", "http://localhost:9002")


def request_study_assistance(
    topic: str,
    explanation: str,
    weak_areas: list[str] | None = None,
    study_buddy_url: str = STUDY_BUDDY_URL,
) -> dict:
    """
    Request supplementary study assistance from the CrewAI Study Buddy.

    Called by the Progress Coach when a student scores below the pass
    threshold and could benefit from a different explanation angle.

    Args:
        topic:           The topic the student is studying.
        explanation:     The original Explainer output (context).
        weak_areas:      Concepts the student struggled with.
        study_buddy_url: URL of the CrewAI Study Buddy A2A service.

    Returns:
        Result dict with keys:
          source:     "crewai_study_buddy"
          topic:      the topic
          assistance: supplementary explanation text
          status:     "complete" | "error"

    Contract:
        Preconditions: topic and explanation are str; weak_areas is None or a list of str; study_buddy_url is a root URL.
        Postconditions: One request with a 180 s timeout is attempted.
        Returns: The assistance reply, or {'error': ...}.
        Raises: None.
    """
    payload = json.dumps({
        "topic":       topic,
        "explanation": explanation,
        "weak_areas":  weak_areas or [],
    })

    return send_task(study_buddy_url, payload, timeout=180.0)


def is_study_buddy_available(
    study_buddy_url: str = STUDY_BUDDY_URL,
) -> bool:
    """
    Check if the CrewAI Study Buddy service is reachable.

    Contract:
        Preconditions: study_buddy_url is a root URL.
        Postconditions: Nothing changes.
        Returns: True iff an Agent Card was fetched.
        Raises: None.
    """
    card = discover_agent(study_buddy_url)
    return bool(card)
