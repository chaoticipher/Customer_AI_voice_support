"""
StyleShop Assistant — FastAPI application entry point.

Run:  uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from backend.config.settings import settings
from backend.config.db import get_client, close_connection, is_mongo_available
from backend.routes.chat import router as chat_router
from backend.utils.session_manager import ensure_indexes as ensure_session_indexes
from backend.services.ticket_service import ensure_indexes as ensure_ticket_indexes
from backend.services.mongo_service import (
    ensure_indexes as ensure_business_indexes,
    seed_sample_data,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

FRONTEND_INDEX = Path(__file__).resolve().parent.parent / "frontend" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("═══ StyleShop Assistant starting up ═══")
    settings.warn_missing()

    try:
        get_client()
        ensure_session_indexes()
        ensure_ticket_indexes()
        ensure_business_indexes()
        seed_sample_data()
    except Exception as exc:
        logger.error("MongoDB startup check failed: %s", exc)

    logger.info("Startup complete. API docs → http://localhost:8000/docs")
    yield

    close_connection()
    logger.info("═══ StyleShop Assistant shut down ═══")


app = FastAPI(
    title="StyleShop Assistant API",
    description="AI-powered ecommerce customer support voice bot with RAG + emotion detection.",
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(chat_router, prefix="/api/v1", tags=["chat"])


@app.get("/", include_in_schema=False)
def serve_frontend():
    if FRONTEND_INDEX.exists():
        return FileResponse(str(FRONTEND_INDEX), media_type="text/html")
    return JSONResponse(status_code=404, content={"detail": "Frontend not found."})


@app.get("/health", tags=["health"])
def health_check():
    return {
        "status": "healthy",
        "service": "StyleShop Assistant",
        "version": "2.0.0",
        "environment": settings.APP_ENV,
        "mongodb": "connected" if is_mongo_available() else "unavailable (in-memory mode)",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
