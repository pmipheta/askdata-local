"""FastAPI application for AskData Local."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .agent import AgentService
from .config import Settings
from .llm import ChatClient, GatewayLLMClient
from .service import AskError, AskService, ConversationStore
from .store import SAMPLE_CSV_PATH, DatasetError, DatasetStore

STATIC_DIR = Path(__file__).resolve().parent / "static"


SAMPLE_QUESTIONS = [
    "Which product category had the highest total revenue in 2024?",
    "Which region grew fastest from Q1 to Q2?",
    "Show monthly total revenue as a line chart.",
    "Which customer segment has the highest average order value?",
    "What was total revenue in March 2024?",
]


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = Field(default=None, max_length=80)


class ClearRequest(BaseModel):
    conversation_id: str


def _dataset_payload(dataset: dict[str, Any], store: DatasetStore) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "preview": store.preview(dataset["id"], 5),
        "sample_questions": SAMPLE_QUESTIONS,
    }


def create_app(
    settings: Settings | None = None,
    *,
    llm: ChatClient | None = None,
    store: DatasetStore | None = None,
    service: AskService | None = None,
    agent_service: AgentService | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    store = store or DatasetStore(settings)
    llm = llm or GatewayLLMClient(settings.gateway_base_url, settings.model, settings.llm_timeout_s)
    service = service or AskService(store, llm, settings, ConversationStore(settings.max_history_turns))
    agent_service = agent_service or AgentService(service, settings=settings)

    app = FastAPI(
        title="AskData Local",
        version=__version__,
        description="Private local AI analyst for CSV files: safe read-only SQL, tables, charts and explanations.",
    )
    app.state.settings = settings
    app.state.store = store
    app.state.service = service
    app.state.agent_service = agent_service

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html", headers={"Cache-Control": "no-cache"})

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "askdata-local",
            "version": __version__,
            "model": settings.model,
            "gateway_base_url": settings.gateway_base_url,
        }

    @app.get("/api/demo")
    async def demo_info() -> dict[str, Any]:
        return {
            "sample_dataset": "retail_sales.csv",
            "description": "192 orders from an online/retail store, January to June 2024.",
            "sample_questions": SAMPLE_QUESTIONS,
        }

    @app.post("/api/datasets")
    async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
        filename = file.filename or "upload.csv"
        if Path(filename).suffix.lower() != ".csv":
            raise HTTPException(status_code=400, detail="Please upload a .csv file.")
        content = await file.read(settings.max_upload_bytes + 1)
        if len(content) > settings.max_upload_bytes:
            raise HTTPException(status_code=400, detail=f"CSV is too large. Maximum size is {settings.max_upload_mb} MB.")
        try:
            dataset = store.create_from_csv_bytes(filename, content)
        except DatasetError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _dataset_payload(dataset, store)

    @app.post("/api/datasets/sample")
    async def demo_dataset() -> dict[str, Any]:
        if not SAMPLE_CSV_PATH.exists():
            raise HTTPException(status_code=500, detail="Sample dataset is not installed.")
        try:
            dataset = store.create_sample(SAMPLE_CSV_PATH)
        except DatasetError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _dataset_payload(dataset, store)

    @app.get("/api/datasets/{dataset_id}")
    async def get_dataset(dataset_id: str) -> dict[str, Any]:
        try:
            dataset = store.load_metadata(dataset_id)
        except DatasetError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return _dataset_payload(dataset, store)

    @app.post("/api/datasets/{dataset_id}/ask")
    async def ask(dataset_id: str, payload: AskRequest) -> dict[str, Any]:
        try:
            return agent_service.ask(dataset_id, payload.question, payload.conversation_id)
        except DatasetError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except AskError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/conversations/clear")
    async def clear_conversation(payload: ClearRequest) -> dict[str, bool]:
        service.conversations.clear(payload.conversation_id)
        return {"cleared": True}

    return app


app = create_app()
