"""FastAPI server for the edited model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .inference import GenerationConfig, build_chat_prompt, generate
from .model_loader import ModelLoader

# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------


class AskRequest(BaseModel):
    question: str
    max_tokens: int = 256
    temperature: float = 0.3
    system_prompt: str | None = None


class AskResponse(BaseModel):
    answer: str
    model: str
    database: str | None


class LoadDatabaseRequest(BaseModel):
    database_dir: str


class LoadDatabaseResponse(BaseModel):
    status: str
    meta: dict[str, Any]


class HealthResponse(BaseModel):
    status: str
    model: str | None
    database: str | None


class DatabaseInfo(BaseModel):
    path: str
    meta: dict[str, Any]


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

_loader: ModelLoader | None = None


def create_app(model_name: str, database_dir: str | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(title="code-savant", version="0.2.0")
    global _loader

    @app.on_event("startup")
    async def startup() -> None:
        global _loader
        _loader = ModelLoader(model_name=model_name)
        _loader.load_base()
        if database_dir:
            _loader.load_database(database_dir)

    # -------------------------------------------------------------------
    # POST /ask
    # -------------------------------------------------------------------
    @app.post("/ask", response_model=AskResponse)
    async def ask(req: AskRequest) -> AskResponse:
        if _loader is None or _loader.model is None:
            raise HTTPException(503, "Model not loaded")

        prompt = build_chat_prompt(
            req.question, _loader.tokenizer, system_msg=req.system_prompt
        )
        cfg = GenerationConfig(
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
        )
        answer = generate(_loader.model, _loader.tokenizer, prompt, cfg)
        return AskResponse(
            answer=answer,
            model=_loader.model_name,
            database=_loader.loaded_database,
        )

    # -------------------------------------------------------------------
    # POST /edit  (upload facts, build NeuralDB)
    # -------------------------------------------------------------------
    @app.post("/edit")
    async def edit_endpoint(facts_json: str, output_dir: str = "/tmp/database") -> dict:
        """Accept raw facts JSON string, build NeuralDB, return database info."""
        import json as _json
        from ..edit.editor import NeuralDBEditor
        from ..edit.database import save_database
        from ..extract.types import CodeFact

        data = _json.loads(facts_json)
        code_facts = [CodeFact.from_dict(f) for f in data["facts"]]
        project = data.get("project", "unknown")

        editor = NeuralDBEditor(model_name=model_name)
        K, R, meta = editor.build_database(code_facts)

        out = Path(output_dir)
        save_database(K, R, meta, out, project)

        return {"status": "ok", "database_dir": str(out), "num_facts": len(code_facts)}

    # -------------------------------------------------------------------
    # POST /load-database
    # -------------------------------------------------------------------
    @app.post("/load-database", response_model=LoadDatabaseResponse)
    async def load_database(req: LoadDatabaseRequest) -> LoadDatabaseResponse:
        if _loader is None:
            raise HTTPException(503, "Model not loaded")

        meta = _loader.load_database(req.database_dir)
        return LoadDatabaseResponse(status="ok", meta=meta)

    # -------------------------------------------------------------------
    # GET /databases
    # -------------------------------------------------------------------
    @app.get("/databases")
    async def list_databases() -> list[DatabaseInfo]:
        """List available databases in the default store."""
        import json as _json
        from ..config import DATABASES_DIR

        results: list[DatabaseInfo] = []
        if not DATABASES_DIR.exists():
            return results
        for meta_path in DATABASES_DIR.rglob("database_meta.json"):
            meta = _json.loads(meta_path.read_text(encoding="utf-8"))
            results.append(DatabaseInfo(path=str(meta_path.parent), meta=meta))
        return results

    # -------------------------------------------------------------------
    # GET /health
    # -------------------------------------------------------------------
    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok" if _loader and _loader.model else "no_model",
            model=_loader.model_name if _loader else None,
            database=_loader.loaded_database if _loader else None,
        )

    return app
