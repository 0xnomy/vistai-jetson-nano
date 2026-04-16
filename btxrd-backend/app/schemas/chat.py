"""Pydantic schemas for chat endpoint."""

from pydantic import BaseModel, Field
from typing import Any, Dict, List


class ChatMessage(BaseModel):
    role: str  # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    image_id: str
    message: str
    analysis: Dict[str, Any]  # full inference result to ground the LLM
    history: List[ChatMessage] = Field(default_factory=list)


class ChatResponse(BaseModel):
    reply: str
