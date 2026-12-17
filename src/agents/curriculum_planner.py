"""
src/agents/curriculum_planner.py

The Curriculum Planner agent.

Responsibility: take a learning goal string and produce a
structured StudyRoadmap with ordered topics, time estimates,
and prerequisites.

This is the simplest agent in the system:
  - No MCP tools (those come in Batch 4)
  - One LLM call with structured JSON output
  - Deterministic parsing into a StudyRoadmap dataclass

It demonstrates the foundational pattern every agent follows:
  read from state → call LLM → parse output → return state update
"""

import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from llm.client import create_chat_client, message_text
from sc_rules.policy import default_policy, validate_roadmap

from graph.state import StudyRoadmap, Topic


# ─────────────────────────────────────────────────────────────────────────────
# System prompt
#
# The system prompt is the "job description" for this agent.
# It stays constant across all calls, only the human message changes.
#
# Key decisions in this prompt:
#   1. "Return ONLY valid JSON", no prose, no markdown fences
#   2. Explicit schema with field names and types
#   3. Clear rules to constrain the output space
#   4. 4–6 topics, enough to demonstrate the study loop
#      without making sessions excessively long during development
# ─────────────────────────────────────────────────────────────────────────────

PLANNER_SYSTEM_PROMPT = """You are an expert curriculum designer. Your job is to
create a structured study roadmap when given a learning goal.

Return ONLY valid JSON with no prose, no markdown code fences, no explanation.
The JSON must match this exact schema:

{
  "goal": "the original learning goal exactly as given",
  "total_weeks": <integer between 1 and 12>,
  "weekly_hours": <integer between 3 and 10>,
  "topics": [
    {
      "title": "Short topic name (3-6 words)",
      "description": "One clear sentence explaining what this topic covers",
      "estimated_minutes": <integer between 30 and 120>,
      "prerequisites": ["title of earlier topic if required, else empty list"],
      "status": "pending"
    }
  ]
}

Rules:
- Order topics from foundational to advanced
- prerequisites must reference earlier topic titles exactly as written
- estimated_minutes is time for one focused study session, not total time
- Aim for 4 to 6 topics, enough depth without being overwhelming
- Every topic must have a clear, specific description
- status must always be "pending"
"""


# ─────────────────────────────────────────────────────────────────────────────
# LLM factory
#
# We create a new LLM instance per call rather than a module-level
# singleton. This avoids subtle state issues in long-running processes
# and makes it easier to test with different configurations.
# ─────────────────────────────────────────────────────────────────────────────

def build_planner_llm() -> BaseChatModel:
    """
    Create the configured chat client for structured roadmap generation.

    Contract:
        Preconditions: Hosted LLM settings are valid.
        Postconditions: No request is sent.
        Returns: A new client in JSON mode.
        Raises: Configuration and client construction errors propagate.
    """
    return create_chat_client(json_mode=True, temperature=0.1)


# ─────────────────────────────────────────────────────────────────────────────
# Output parser
#
# Separated from the node function so it can be tested independently
# without running an LLM call.
# ─────────────────────────────────────────────────────────────────────────────

def _integer(value, field):
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a number")
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be a number") from exc


def parse_roadmap_json(json_string: str) -> StudyRoadmap:
    """
    Parse the LLM's JSON output into a StudyRoadmap dataclass.

    Args:
        json_string: Raw string output from the LLM.

    Returns:
        A populated StudyRoadmap instance.

    Raises:
        ValueError: If the JSON is invalid or missing required fields.
                    The node catches this and returns an error state.

    Contract:
        Preconditions: json_string is a JSON object matching the planner schema.
        Postconditions: The roadmap satisfies every policy rule.
        Returns: A new immutable StudyRoadmap.
        Raises: ValueError if a precondition or rule fails.
    """
    try:
        data = json.loads(json_string)
    except (json.JSONDecodeError, TypeError) as e:
        raise ValueError(
            "LLM returned invalid JSON.\n"
            f"Error: {e}\n"
            f"Raw output (first 300 chars): {str(json_string)[:300]}"
        )

    # Validate required top-level fields
    if not isinstance(data, dict):
        raise ValueError("Roadmap must be a JSON object")
    required = ["goal", "total_weeks", "topics"]
    for field in required:
        if field not in data:
            raise ValueError(f"LLM JSON missing required field: '{field}'")

    if not isinstance(data["topics"], list):
        raise ValueError("LLM JSON 'topics' must be a non-empty list")

    # Build Topic objects
    topics = []
    for i, t in enumerate(data["topics"]):
        if not isinstance(t, dict):
            raise ValueError(f"Topic {i} must be a JSON object")
        # Validate each topic has required fields
        for field in ["title", "description", "estimated_minutes"]:
            if field not in t:
                raise ValueError(
                    f"Topic {i} missing required field: '{field}'"
                )
        topics.append(Topic(
            title=t["title"],
            description=t["description"],
            estimated_minutes=_integer(t["estimated_minutes"], "estimated_minutes"),
            prerequisites=t.get("prerequisites", []),
            status=t.get("status", "pending"),
        ))

    roadmap = StudyRoadmap(
        goal=data["goal"],
        total_weeks=_integer(data["total_weeks"], "total_weeks"),
        weekly_hours=_integer(data.get("weekly_hours", 5), "weekly_hours"),
        topics=topics,
    )
    validate_roadmap(roadmap, default_policy())
    return roadmap


# ─────────────────────────────────────────────────────────────────────────────
# The LangGraph node
#
# This is what LangGraph calls. It receives the full state dict and
# returns a partial update dict with only the keys it changed.
# ─────────────────────────────────────────────────────────────────────────────

def curriculum_planner_node(state: dict) -> dict:
    """
    LangGraph node: Curriculum Planner

    Reads:
        state["goal"]: the user's learning goal

    Writes:
        state["roadmap"]  : populated StudyRoadmap on success
        state["messages"]: the LLM messages (prompt + response)
        state["error"]    : error message string on failure, None on success

    Flow:
        1. Extract goal from state
        2. Build LLM messages (system prompt + human message)
        3. Call the configured model
        4. Parse JSON response into StudyRoadmap
        5. Return partial state update

    Contract:
        Preconditions: state has a str under 'goal'.
        Postconditions: state is not modified.
        Returns: A partial state: the roadmap on success, otherwise a non-empty 'error'.
        Raises: LLM and parse failures are returned, not raised.
    """
    goal = state.get("goal", "").strip()

    if not goal:
        return {"error": "No learning goal provided. Set state['goal'] before running."}

    print(f"\n[Curriculum Planner] Building roadmap for: '{goal}'")

    # Build the message list.
    # SystemMessage = the agent's instructions (constant)
    # HumanMessage  = the specific request (changes per call)
    messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(content=f"Create a study roadmap for this learning goal: {goal}"),
    ]

    try:
        llm = build_planner_llm()
        metadata = getattr(llm, "metadata", None) or {}
        print(f"[Curriculum Planner] Calling {metadata.get('llm_model', 'configured model')}...")
        response = llm.invoke(messages)
    except Exception as e:
        print(f"[Curriculum Planner] LLM call failed: {e}")
        return {
            "error": f"LLM call failed: {e}",
            "messages": messages,
        }

    try:
        roadmap = parse_roadmap_json(message_text(response))
    except ValueError as e:
        print(f"[Curriculum Planner] Parse error: {e}")
        # Return error state, the graph can route to an error handler
        return {
            "error": str(e),
            "messages": messages + [response],
        }

    # Success, log what was created
    print(f"[Curriculum Planner] Created roadmap: {len(roadmap.topics)} topics, "
          f"{roadmap.total_weeks} weeks")
    for i, topic in enumerate(roadmap.topics, 1):
        prereqs = f" (needs: {', '.join(topic.prerequisites)})" if topic.prerequisites else ""
        print(f"  {i}. {topic.title}{prereqs}, {topic.estimated_minutes} min")

    # Return partial state update.
    # Only include the keys we changed.
    # LangGraph merges this into the full state.
    return {
        "roadmap": roadmap,
        "messages": messages + [response],
        "error": None,
    }
