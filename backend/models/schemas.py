"""
Pydantic models used for request/response validation and internal data contracts.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional
from pydantic import BaseModel, Field, field_validator


# ─────────────────────────────────────────────────────────
# API Request / Response
# ─────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    """Payload sent by the frontend on every turn."""
    message: str = Field(..., min_length=1, max_length=2_000, description="User message text")
    session_id: str = Field(..., min_length=1, max_length=128, description="Unique session identifier")

    @field_validator("message", "session_id", mode="before")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        return v.strip()


class ChatResponse(BaseModel):
    """Payload returned to the frontend after each turn."""
    reply: str = Field(..., description="Bot text reply")
    audio: Optional[str] = Field(None, description="Base64-encoded MP3 audio from AWS Polly")
    session_id: str = Field(..., description="Echo of the session_id for client reference")
    intent: Optional[str] = Field(None, description="Detected intent for this turn")
    tone: Optional[str] = Field(None, description="Detected user tone (angry, neutral, polite)")
    customer_data: Optional[dict[str, Any]] = Field(None, description="Customer profile from DB")
    order_data: Optional[dict[str, Any]] = Field(None, description="Order details from DB")
    ticket_id: Optional[str] = Field(None, description="Ticket ID if one was created/fetched")
