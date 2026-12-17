"""
src/a2a_services/quiz_service.py

The Quiz Generator exposed as a standalone A2A service.

This turns the quiz_generator agent logic into a network service
that any A2A-compatible agent can call, regardless of framework.

Architecture:
  - A2A server (Starlette/uvicorn) handles HTTP and protocol
  - QuizAgentExecutor contains the actual quiz logic
  - Agent Card describes capabilities to callers
  - InMemoryTaskStore tracks task state

Run standalone:
  python src/a2a_services/quiz_service.py

Then discover:
  curl http://localhost:9001/.well-known/agent-card.json

Submit a task:
  See src/a2a_services/a2a_client.py for the client.
"""

import asyncio
import json
import sys
from pathlib import Path
from time import monotonic
from uuid import uuid4

# Ensure src/ is on path when running as script
sys.path.insert(0, str(Path(__file__).parent.parent))

import uvicorn
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.apps import A2AStarletteApplication
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.utils import new_agent_text_message
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
    TextPart,
)

from agents.quiz_generator import GradingUnavailableError, generate_questions, grade_answer


_MAX_QUIZ_SETS = 128
_QUIZ_TTL_SECONDS = 30 * 60


# ─────────────────────────────────────────────────────────────────────────────
# Agent Card
#
# The Agent Card is the "business card" of this A2A service.
# It's served automatically at /.well-known/agent-card.json
# Any caller fetches this first to discover what the service can do.
# ─────────────────────────────────────────────────────────────────────────────

QUIZ_SKILL = AgentSkill(
    id="generate_and_grade_quiz",
    name="Generate and Grade Quiz",
    description=(
        "Given a topic and optional explanation text, generates quiz questions "
        "that test conceptual understanding. Submit answers in question order "
        "with the returned quiz_id to receive scores and identified weak areas."
    ),
    tags=["quiz", "assessment", "education", "grading"],
    examples=[
        "Generate a quiz on Python closures",
        "Submit answers for the quiz identified by quiz_id",
    ],
)

QUIZ_AGENT_CARD = AgentCard(
    name="Quiz Generator Service",
    description=(
        "A specialised quiz generation and grading service built with LangGraph. "
        "Generates questions that test genuine understanding, grades answers "
        "using LLM-as-judge, and identifies weak areas for further study. "
        "Framework-agnostic: works with any A2A-compatible agent."
    ),
    url="http://localhost:9001/",
    version="1.0.0",
    defaultInputModes=["text"],
    defaultOutputModes=["text"],
    capabilities=AgentCapabilities(streaming=False),
    skills=[QUIZ_SKILL],
)


# ─────────────────────────────────────────────────────────────────────────────
# Agent Executor
#
# The AgentExecutor is where the actual work happens.
# The A2A framework calls execute() for every incoming task.
# We parse the request, run quiz logic, and emit the result.
# ─────────────────────────────────────────────────────────────────────────────

class QuizAgentExecutor(AgentExecutor):
    """
    Handles incoming A2A quiz tasks.

    Request format (JSON in the text part):
    {
        "topic":       "Python Closures",
        "explanation": "A closure is...",   (optional)
        "answers":     ["answer 1", ...],   (optional, omit to get questions)
        "quiz_id":     "..."                (required for grading)
    }

    Response format (JSON in the text part):
    {
        "status":   "questions_ready" | "graded" | "error",
        "topic":    "Python Closures",
        "quiz_id":  "...",              (on success)
        "questions": [...],            (on success)
        "score":    0.75,              (only when answers provided)
        "graded_questions": [...],     (only when answers provided)
        "weak_areas": [...]            (only when answers provided)
    }

    Answers correspond to the first questions in the exact order returned.
    Question sets expire after 30 minutes and are retained in memory up to
    the service's capacity.
    """

    def __init__(self) -> None:
        self._quizzes: dict[str, tuple[float, str, list[dict]]] = {}

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """
        Process an incoming quiz task.

        Contract:
            Preconditions: context holds a message; event_queue is open.
            Postconditions: One reply message is put on event_queue.
            Raises: AssertionError if context has no message; model output of an unexpected shape may propagate errors.
        """

        # ── Parse request ─────────────────────────────────────────────
        request_text = ""
        assert context.message is not None, "A2A request has no message"
        for part in context.message.parts:
            # Each Part is a wrapper; the concrete TextPart is in .root
            if isinstance(part.root, TextPart):
                request_text += part.root.text

        try:
            request_data = json.loads(request_text)
        except json.JSONDecodeError:
            # If it's not JSON, treat the whole thing as a topic
            request_data = {"topic": request_text, "explanation": ""}

        if not isinstance(request_data, dict):
            result = {"status": "error", "error": "Quiz request must be a JSON object."}
        else:
            topic = request_data.get("topic", "General Knowledge")
            print(f"[Quiz A2A] Task received: topic='{topic}'")
            try:
                result = await self._quiz_result(
                    topic,
                    request_data.get("explanation", ""),
                    request_data.get("answers", []),
                    request_data.get("quiz_id"),
                )
            except GradingUnavailableError as error:
                result = {"status": "error", "topic": topic, "error": str(error)}

        print(f"[Quiz A2A] Task complete: status={result['status']}")
        await event_queue.enqueue_event(new_agent_text_message(json.dumps(result, indent=2)))

    async def _quiz_result(
        self, topic: str, explanation: str, provided_answers: object, quiz_id: object
    ) -> dict:
        if not isinstance(provided_answers, list) or any(
            not isinstance(answer, str) for answer in provided_answers
        ):
            raise GradingUnavailableError("Answers must be a list of strings.")

        if quiz_id is None and not provided_answers:
            questions_data = await asyncio.to_thread(generate_questions, topic, explanation, 3)
            new_quiz_id = uuid4().hex
            if len(self._quizzes) >= _MAX_QUIZ_SETS:
                del self._quizzes[next(iter(self._quizzes))]
            self._quizzes[new_quiz_id] = (monotonic() + _QUIZ_TTL_SECONDS, topic, questions_data)
            return {
                "status": "questions_ready",
                "topic": topic,
                "quiz_id": new_quiz_id,
                "questions": questions_data,
                "message": (
                    "Submit the quiz_id and answers in question order to grade."
                ),
            }

        if not isinstance(quiz_id, str) or not quiz_id.strip():
            raise GradingUnavailableError("A valid quiz_id is required to submit answers.")
        quiz = self._quizzes.get(quiz_id)
        if quiz is None:
            raise GradingUnavailableError("Quiz ID is unknown or expired. Request a new quiz.")
        expires_at, topic, questions_data = quiz
        if monotonic() >= expires_at:
            del self._quizzes[quiz_id]
            raise GradingUnavailableError("Quiz ID is unknown or expired. Request a new quiz.")
        if not provided_answers:
            raise GradingUnavailableError("Submit at least one answer to grade.")
        if len(provided_answers) > len(questions_data):
            raise GradingUnavailableError("There are more answers than available questions.")

        graded = []
        total_score = 0.0
        weak_areas = []

        for q_data, answer in zip(questions_data, provided_answers):
            grade = await asyncio.to_thread(
                grade_answer,
                q_data["question"],
                q_data["expected_answer"],
                answer,
            )
            score = float(grade.get("score", 0.0))
            total_score += score
            missing = grade.get("missing_concept", "")
            if missing:
                weak_areas.append(missing)

            graded.append({
                "question":  q_data["question"],
                "answer":    answer,
                "score":     score,
                "correct":   bool(grade.get("correct", False)),
                "feedback":  grade.get("feedback", ""),
            })

        return {
            "status":           "graded",
            "topic":            topic,
            "quiz_id":          quiz_id,
            "score":            total_score / len(graded),
            "questions":        questions_data,
            "graded_questions": graded,
            "weak_areas":       list(set(weak_areas)),
        }

    async def cancel(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """
        Handle task cancellation, not needed for synchronous quiz tasks.

        Contract:
            Preconditions: context and event_queue come from the A2A server.
            Postconditions: Nothing changes; requests are not cancellable.
            Raises: None.
        """
        pass


# ─────────────────────────────────────────────────────────────────────────────
# Server setup
# ─────────────────────────────────────────────────────────────────────────────

def create_quiz_server():
    """
    Build the A2A Starlette application.

    Contract:
        Preconditions: None.
        Postconditions: No port is opened.
        Returns: A new ASGI application serving the quiz agent.
        Raises: None.
    """
    request_handler = DefaultRequestHandler(
        agent_executor=QuizAgentExecutor(),
        task_store=InMemoryTaskStore(),
    )
    app = A2AStarletteApplication(
        agent_card=QUIZ_AGENT_CARD,
        http_handler=request_handler,
    )
    return app.build()


if __name__ == "__main__":
    print("[Quiz A2A Service] Starting on http://localhost:9001")
    print("[Quiz A2A Service] Agent Card: "
          "http://localhost:9001/.well-known/agent-card.json")
    print("[Quiz A2A Service] Press Ctrl+C to stop\n")
    uvicorn.run(create_quiz_server(), host="0.0.0.0", port=9001, log_level="warning")
