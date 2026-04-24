"""
MongoDB connection management.
Uses a module-level singleton client to reuse connections across requests.
Returns None gracefully when MongoDB is unavailable so the bot can fall
back to in-memory operation.
"""

import logging
from pymongo import MongoClient
from pymongo.database import Database
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError, OperationFailure
from backend.config.settings import settings

logger = logging.getLogger(__name__)

_client: MongoClient | None = None
_tried: bool = False


def get_client() -> MongoClient | None:
    """Return (or lazily create) the shared MongoClient instance.
    Returns *None* if connection/auth fails (non-fatal)."""
    global _client, _tried
    if _client is not None:
        return _client
    if _tried:
        return None  # already failed once — don't retry every request
    _tried = True
    try:
        c = MongoClient(
            settings.MONGO_URI,
            serverSelectionTimeoutMS=5_000,
            connectTimeoutMS=10_000,
            socketTimeoutMS=10_000,
            maxPoolSize=50,
            minPoolSize=5,
        )
        c.admin.command("ping")
        _client = c
        logger.info("MongoDB connected — URI: %s  DB: %s", settings.MONGO_URI, settings.MONGO_DB_NAME)
    except (ConnectionFailure, ServerSelectionTimeoutError, OperationFailure) as exc:
        _client = None
        logger.warning("MongoDB unavailable (%s). Running in-memory mode.", exc)
    return _client


def is_mongo_available() -> bool:
    """Return True if MongoDB is reachable and authenticated."""
    return get_client() is not None


def get_db() -> Database | None:
    """Return the application database, or None if MongoDB is unavailable."""
    client = get_client()
    if client is None:
        return None
    return client[settings.MONGO_DB_NAME]


def close_connection() -> None:
    """Gracefully close the MongoDB client (called on app shutdown)."""
    global _client, _tried
    if _client is not None:
        _client.close()
        _client = None
        _tried = False
        logger.info("MongoDB connection closed.")
