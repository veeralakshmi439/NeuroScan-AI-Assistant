from __future__ import annotations

import threading
import time
import uuid
from collections import defaultdict, deque
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from app.routes.auth import get_required_current_user
from app.services.assistant_agent import clear_conversation_memory, run_support_agent
from app.services.db import (
    clear_assistant_messages,
    list_assistant_messages,
    save_assistant_message,
)

router = APIRouter(prefix="/api/support/chat", tags=["Support Assistant"])

# Lightweight sliding-window per-user rate limiter (25 requests per 60 seconds)
_RATE_LIMIT_MAX = 25
_RATE_LIMIT_WINDOW_S = 60.0
_rate_buckets: dict[str, deque[float]] = defaultdict(deque)
_rate_lock = threading.Lock()


def _check_rate_limit(user_id: str) -> None:
    now = time.monotonic()
    with _rate_lock:
        q = _rate_buckets[user_id]
        while q and (now - q[0]) > _RATE_LIMIT_WINDOW_S:
            q.popleft()
        if len(q) >= _RATE_LIMIT_MAX:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many messages sent. Please wait a moment and try again.",
            )
        q.append(now)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    preferred_language: str = Field(default="en", pattern="^(en|te|hi)$")
    current_page: Optional[str] = Field(default="dashboard", max_length=60)
    conversation_id: Optional[str] = Field(default=None, max_length=64)


@router.post("")
def chat_with_assistant(
    payload: ChatRequest,
    current_user: dict = Depends(get_required_current_user),
) -> dict:
    # Strictly derive identity and role from verified backend auth (never trust frontend role)
    uid = current_user["id"]
    role = current_user["role"]
    _check_rate_limit(uid)

    conv_id = payload.conversation_id or f"CONV-{uid}-{uuid.uuid4().hex[:6]}"
    msg_text = payload.message.strip()
    if not msg_text:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    save_assistant_message(uid, conv_id, "user", msg_text, payload.preferred_language, None)
    try:
        result = run_support_agent(
            user=current_user,
            message=msg_text,
            preferred_language=payload.preferred_language,
            current_page=payload.current_page,
            conversation_id=conv_id,
        )
    except Exception:
        return {
            "conversation_id": conv_id,
            "reply": "I couldn't retrieve the requested information right now because the database service encountered an error. Please try again shortly.",
            "language": payload.preferred_language,
            "intent": "service_error",
            "category": "error",
            "role_mode": role,
            "actions": [],
            "follow_ups": [],
        }
    bot_msg = save_assistant_message(
        uid, conv_id, "assistant", result["reply"], result["language"], result["intent"]
    )
    return {
        "conversation_id": conv_id,
        "reply": result["reply"],
        "language": result["language"],
        "intent": result["intent"],
        "category": result.get("category", "application_help"),
        "actions": result.get("actions", []),
        "follow_ups": result.get("follow_ups", []),
        "role_mode": role,
        "message_id": bot_msg["id"],
        "created_at": bot_msg["created_at"],
    }


@router.get("/history")
def get_chat_history(
    current_user: dict = Depends(get_required_current_user),
) -> list[dict]:
    return list_assistant_messages(current_user["id"], limit=40)


@router.delete("/history")
def reset_chat_history(
    current_user: dict = Depends(get_required_current_user),
) -> dict:
    clear_conversation_memory(current_user["id"])
    deleted = clear_assistant_messages(current_user["id"])
    return {"cleared": True, "deleted": deleted}
