"""
Application settings loaded from environment variables / .env file.
All services import the singleton `settings` instance.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Resolve .env file relative to project root (styleshop-bot/.env)
_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(_ROOT / ".env")


class Settings:
    # ── OpenAI ────────────────────────────────────────────
    OPENAI_API_KEY: str = os.environ.get("OPENAI_API_KEY", "")
    OPENAI_MODEL: str = os.environ.get("OPENAI_MODEL", "gpt-4o")

    # ── AWS Polly ─────────────────────────────────────────
    AWS_ACCESS_KEY: str = os.environ.get("AWS_ACCESS_KEY", "")
    AWS_SECRET_KEY: str = os.environ.get("AWS_SECRET_KEY", "")
    AWS_REGION: str = os.environ.get("AWS_REGION", "us-east-1")
    POLLY_VOICE_ID: str = os.environ.get("POLLY_VOICE_ID", "Joanna")
    POLLY_ENGINE: str = os.environ.get("POLLY_ENGINE", "neural")

    # ── MongoDB Atlas ─────────────────────────────────────
    MONGO_URI: str = os.environ.get("MONGO_URI", "mongodb+srv://sid:Siddhant1234@cluster0.do0htis.mongodb.net/")
    MONGO_DB_NAME: str = os.environ.get("MONGO_DB_NAME", "Customer_Supportvoicebot")

    # ── Collection names ──────────────────────────────────
    COLL_CUSTOMERS: str = "customer_data"
    COLL_ORDERS: str = "order_data"
    COLL_COMPLAINTS: str = "Complain_data"
    COLL_SESSIONS: str = "sessions"

    # ── App ───────────────────────────────────────────────
    APP_ENV: str = os.environ.get("APP_ENV", "development")
    MAX_HISTORY_MESSAGES: int = int(os.environ.get("MAX_HISTORY_MESSAGES", "30"))

    def warn_missing(self) -> None:
        """Log warnings for missing critical variables (non-fatal)."""
        import logging
        logger = logging.getLogger(__name__)
        checks = {
            "OPENAI_API_KEY": self.OPENAI_API_KEY,
            "AWS_ACCESS_KEY": self.AWS_ACCESS_KEY,
            "AWS_SECRET_KEY": self.AWS_SECRET_KEY,
            "MONGO_URI": self.MONGO_URI,
        }
        missing = [k for k, v in checks.items() if not v]
        if missing:
            logger.warning(
                "Missing or empty environment variables: %s — "
                "update your .env file before going to production.",
                ", ".join(missing),
            )


settings = Settings()
