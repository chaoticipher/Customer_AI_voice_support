"""
Chat router — POST /api/v1/chat

Flow:
  frontend → POST /api/v1/chat
           → load/create session (MongoDB)
           → OpenAI (RAG + tool-calling + emotion-aware response)
           → AWS Polly (TTS)
           → save session (MongoDB)
           → return {reply, audio, session_id, intent, tone, customer_data, order_data, ticket_id}
"""

import logging
from fastapi import APIRouter, HTTPException, status
from backend.models.schemas import ChatRequest, ChatResponse
from backend.utils.session_manager import (
    get_or_create_session,
    add_message,
    save_session,
    update_context,
)
from backend.services.openai_service import process_conversation
from backend.services.polly_service import synthesize_speech

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Send a message to the StyleShop Assistant",
)
def chat_endpoint(request: ChatRequest) -> ChatResponse:
    session_id   = request.session_id
    user_message = request.message

    try:
        # 1. Load / create session
        session = get_or_create_session(session_id)

        # 2. Append user turn
        add_message(session, "user", user_message)

        # 3. OpenAI: generate reply (+ optional tool calls with DB data)
        reply, context_updates = process_conversation(
            messages=session["messages"],
            context=session["context"],
            session_id=session_id,
        )

        # 4. Append assistant turn
        add_message(session, "assistant", reply)

        # 5. Merge context updates
        update_context(session, context_updates)

        # 6. Persist session
        save_session(session)

        # 7. Text → Speech (AWS Polly)
        audio_base64 = synthesize_speech(reply)

        # 8. Build response with enriched data
        ctx = session["context"]

        return ChatResponse(
            reply=reply,
            audio=audio_base64,
            session_id=session_id,
            intent=ctx.get("intent"),
            tone=context_updates.get("tone"),
            customer_data=ctx.get("customer_data"),
            order_data=ctx.get("order_data"),
            ticket_id=ctx.get("ticket_id"),
        )

    except HTTPException:
        raise

    except Exception as exc:
        logger.error(
            "Unhandled error in chat_endpoint — session: %s  error: %s",
            session_id, exc, exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred. Please try again.",
        )


@router.get("/chat/health", tags=["chat"], summary="Chat subsystem health")
def chat_health():
    return {"status": "ok", "subsystem": "chat"}
