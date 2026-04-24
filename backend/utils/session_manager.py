"""
Session manager — CRUD operations for conversation sessions stored in MongoDB.

Schema:
  {
    "session_id":  str,
    "messages":    [{"role": str, "content": str}, ...],
    "context": {
        "order_id":       str | None,
        "customer_name":  str | None,
        "customer_id":    str | None,
        "intent":         str | None,
        "ticket_id":      str | None,
        "verified":       bool,
        "resolved":       bool,
        "customer_data":  dict | None,
        "order_data":     dict | None,
    },
    "created_at":  datetime,
    "updated_at":  datetime,
  }
"""

import logging
from datetime import datetime
from pymongo import DESCENDING
from backend.config.db import get_db, is_mongo_available
from backend.config.settings import settings

logger = logging.getLogger(__name__)

# In-memory fallback store (used when MongoDB is unreachable)
_mem_sessions: dict[str, dict] = {}

_DEFAULT_CONTEXT = {
    "order_id": None,
    "customer_name": None,
    "customer_id": None,
    "intent": None,
    "ticket_id": None,
    "ticket_data": None,
    "verified": False,
    "resolved": False,
    "suggest_exchange": False,
    "customer_data": None,
    "order_data": None,
}


# ─────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────

def get_or_create_session(session_id: str) -> dict:
    """
    Load a session from MongoDB, or create a fresh one if not found.
    Falls back to in-memory dict when MongoDB is unavailable.
    """
    db = get_db()

    if db is not None:
        try:
            doc = db[settings.COLL_SESSIONS].find_one(
                {"session_id": session_id},
                {"_id": 0},
            )
            if doc is None:
                doc = _build_new_session(session_id)
                db[settings.COLL_SESSIONS].insert_one({**doc})
                logger.info("New session created (MongoDB): %s", session_id)
            else:
                logger.debug("Loaded existing session: %s (%d messages)", session_id, len(doc["messages"]))
            return doc
        except Exception as exc:
            logger.warning("MongoDB session read failed (%s), using in-memory.", exc)

    # In-memory fallback
    if session_id not in _mem_sessions:
        _mem_sessions[session_id] = _build_new_session(session_id)
        logger.info("New session created (in-memory): %s", session_id)
    return _mem_sessions[session_id]


def save_session(session: dict) -> None:
    """Persist the session document back to MongoDB (full replace / upsert).
    Silently skips if MongoDB is unavailable (in-memory sessions stay in _mem_sessions)."""
    session["updated_at"] = datetime.utcnow()
    db = get_db()
    if db is not None:
        try:
            db[settings.COLL_SESSIONS].replace_one(
                {"session_id": session["session_id"]},
                {k: v for k, v in session.items() if k != "_id"},
                upsert=True,
            )
            logger.debug("Session saved: %s", session["session_id"])
        except Exception as exc:
            logger.warning("MongoDB session save failed (%s), data kept in-memory.", exc)


def add_message(session: dict, role: str, content: str) -> None:
    """Append a message to the in-memory session (does not persist — call save_session)."""
    session["messages"].append({"role": role, "content": content})


def update_context(session: dict, updates: dict) -> None:
    """
    Merge non-None values from *updates* into the session context.
    Accepts any key from the default schema plus dynamically added keys.
    """
    ctx = session.setdefault("context", dict(_DEFAULT_CONTEXT))
    for key, value in updates.items():
        if value is not None:
            ctx[key] = value


def ensure_indexes() -> None:
    """Create necessary MongoDB indexes (called once at startup). No-op if MongoDB is down."""
    db = get_db()
    if db is None:
        logger.info("Skipping session indexes — MongoDB unavailable.")
        return
    db[settings.COLL_SESSIONS].create_index("session_id", unique=True, background=True)
    db[settings.COLL_SESSIONS].create_index(
        [("updated_at", DESCENDING)], background=True
    )
    logger.info("MongoDB indexes ensured for '%s'", settings.COLL_SESSIONS)


# ─────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────

def _build_new_session(session_id: str) -> dict:
    now = datetime.utcnow()
    return {
        "session_id": session_id,
        "messages": [],
        "context": dict(_DEFAULT_CONTEXT),
        "created_at": now,
        "updated_at": now,
    }
