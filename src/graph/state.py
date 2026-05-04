
from __future__ import annotations
import json 
from dataclasses import dataclass, field, asdict
from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


@dataclass
class Topic:
    """A single topic within the study roadmap"""
    title: str 
    description: str 
    estimated_minutes: int 
    prerequisites: list[str] = field(default_factory=list)
    status: str = "pending"


    def to_dict(self) -> dict:
        return asdict(self)
    

    @classmethod
    def from_dict(cls, data: dict) -> "Topic":
        return cls(
            title = data["title"],
            description = data["description"],
            estimated_minutes = data["estimated_minutes"],
            prerequisites = data.get("prerequisites", []),
            status = data.get("status", "pending")
        )
    

@dataclass
class StudyRoadmap:
    """the full study plan produced by the curriculum Planner"""
    goal: str 
    total_weeks: int 
    topics: list[Topic]
    weekly_hours: int = 5 


    def is_complete(self)->bool:
        return all(t.status in ("completed", "needs_review") for t in self.topics)



@dataclass
class QuizResult:
    """The complete result of one quiz session on a single topic."""
    topic: str 
    questions: list
    score: float 
    weak_areas: list[str]
    timestamp: str = ""


    def passed(self) -> bool:
        return self.score >= 0.5 



class AgentState(TypedDict):
    """The shared state for the learning Accelerator graph
    Partial updates: when a node {"approved": True}, LangGraph
    merges that into the exisiting state. It does NOT replace Nodes only return the keys they changed.

    The one exception is `messages`: it uses the add_messages reducer which appends to the list instead of replacing it.
    """ 
    messages: Annotated[list[BaseMessage], add_messages]
    sessiod_id: str 
    goal: str
    roadmap: StudyRoadmap | None 
    approved: bool 
    current_topic_index: int 
    quiz_results: list[QuizResult]
    weak_areas: list[str]
    study_materials_path: str 
    error: str | None 
