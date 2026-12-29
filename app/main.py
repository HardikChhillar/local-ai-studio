"""Run with:  uvicorn app.main:app --port 8000"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.config import get_settings
from app.database.db import init_db
from app.logging_setup import setup_logging
from app.services import container

log = logging.getLogger("startup")


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    s = get_settings()
    init_db()
    log.info("Chat model: %s | embeddings: %s | data: %s", s.chat_model, s.embedding_model, s.runtime_dir)
    for p in container.get_router().status():  # startup checks: report, never crash
        log.info("[%s] %s -> %s: %s", p.task, p.display_name, p.status, p.detail)
    yield


app = FastAPI(title="Local AI Studio", version="1.0.0", lifespan=lifespan,
              description="Local-first chat (DeepSeek/Ollama), image (Qwen-Image/ComfyUI) and video (MiniMax-H3) with RAG and BOQ tools.")
app.include_router(router)
