from pathlib import Path

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from fastapi import FastAPI
from contextlib import asynccontextmanager

from app.api.auth import router as auth_router
from app.api.collections import router as collections_router
from app.api.health import router as health_router
from app.api.documents import router as documents_router
from app.api.indexing import router as indexing_router
from app.api.search import router as search_router
from app.api.answers import router as answers_router
from app.core.request_journal import AskJournalMiddleware
from app.services.embeddings import EMBEDDINGS
from app.services.generation import HTTP_WORKER
from app.services.parsing import PARSER

@asynccontextmanager
async def lifespan(app):
    try:
        yield
    finally:
        EMBEDDINGS.close()
        HTTP_WORKER.close()
        PARSER.close()

app = FastAPI(
    title="Локальный ассистент по документам",
    version="0.1.0",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)

app.add_middleware(AskJournalMiddleware)

app.include_router(health_router)
app.include_router(auth_router)
app.include_router(collections_router)
app.include_router(documents_router)
app.include_router(indexing_router)
app.include_router(search_router)
app.include_router(answers_router)

WEB_DIRECTORY = Path(__file__).with_name("web")
app.mount("/assets", StaticFiles(directory=WEB_DIRECTORY), name="assets")


@app.get("/", include_in_schema=False)
async def web_home():
    return FileResponse(WEB_DIRECTORY / "index.html")

