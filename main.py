"""
main.py
=======
FastAPI application entry point.

Routes:
  GET  /health                          → Ollama + model health check
  GET  /datasets                        → List available CSVs in /uploads/
  POST /datasets/load                   → Load a dataset into memory
  POST /chat                            → Main chat endpoint (streaming SSE)
  POST /chat/clear                      → Clear session history
  GET  /sessions/{session_id}           → Session info
  DELETE /sessions/{session_id}         → Delete a session

Chat pipeline (per request):
  1. Load dataset (from cache or disk)
  2. Build/retrieve column index (RAG)
  3. Classify intent
  4. If data needed: RAG → SQL generation → validation → execution
  5. Build final prompt (schema + history + data context)
  6. Stream Ollama response
  7. Store exchange in session history
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

import config
import core.session as session_store
from core import dataset as dataset_module
from core.intent import classify
from core.llm import health as llm_health
from core.llm import stream_chat
from core.rag import ColumnIndex, retrieve
from core.sql_executor import QueryResult, execute, results_to_context
from core.sql_generator import generate as generate_sql
from core.sql_validator import ValidationError, validate
from models.schemas import (
    ChatRequest,
    ChatResponse,
    ClearSessionRequest,
    HealthResponse,
    IntentType,
    LoadDatasetRequest,
    MessageRole,
)
from prompts.builder import build as build_prompt

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s  %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("chatbot.main")


# ── App lifecycle ─────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("DataInsights Chatbot starting...")
    logger.info(f"Uploads directory : {config.UPLOADS_DIR.resolve()}")
    logger.info(f"Chat model        : {config.CHAT_MODEL}")
    logger.info(f"Embed model       : {config.EMBED_MODEL}")

    # Background task: purge expired sessions every 30 minutes
    async def _cleanup_loop():
        while True:
            await asyncio.sleep(30 * 60)
            session_store.purge_expired()

    task = asyncio.create_task(_cleanup_loop())
    yield
    task.cancel()
    logger.info("Chatbot shutting down.")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="DataInsights Chatbot",
    description="Local-first AI chatbot for querying CSV datasets via natural language.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═════════════════════════════════════════════════════════════════════════════
# ROUTES
# ═════════════════════════════════════════════════════════════════════════════

@app.get("/health", response_model=HealthResponse)
async def health():
    """Check if Ollama is running and models are available."""
    status = await llm_health()
    return HealthResponse(
        status="ok" if status["reachable"] else "degraded",
        ollama=status["reachable"],
        chat_model=config.CHAT_MODEL,
        embed_model=config.EMBED_MODEL,
    )


@app.get("/datasets")
async def list_datasets():
    """List all CSV files available in the uploads directory."""
    files = dataset_module.list_available()
    return {"datasets": files, "count": len(files)}


@app.post("/datasets/load")
async def load_dataset(req: LoadDatasetRequest):
    """
    Load a dataset into memory and build its RAG column index.
    Must be called before starting a chat session on that dataset.
    Idempotent — safe to call multiple times.
    """
    try:
        loaded = dataset_module.load(req.dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.exception(f"Failed to load dataset: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))

    return {
        "success": True,
        "dataset": loaded.info().model_dump(),
    }


@app.post("/chat")
async def chat(req: ChatRequest):
    """
    Main chat endpoint. Returns a Server-Sent Events stream.

    Each SSE event is one of:
      data: {"type": "token",  "content": "..."}
      data: {"type": "meta",   "intent": "...", "sql": "...", "columns_used": [...]}
      data: {"type": "error",  "content": "..."}
      data: {"type": "done"}
    """
    return StreamingResponse(
        _chat_pipeline(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/chat/clear")
async def clear_session(req: ClearSessionRequest):
    """Clear the chat history for a session (keep dataset loaded)."""
    sess = session_store.get(req.session_id)
    if sess:
        sess.clear_history()
        return {"success": True, "message": "Chat history cleared"}
    return {"success": False, "message": "Session not found"}


@app.get("/sessions/{session_id}")
async def get_session(session_id: str):
    """Return info about an active session."""
    sess = session_store.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    return sess.info_dict()


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a session and free its dataset from memory."""
    deleted = session_store.delete(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"success": True}


# ═════════════════════════════════════════════════════════════════════════════
# CHAT PIPELINE
# ═════════════════════════════════════════════════════════════════════════════

async def _chat_pipeline(req: ChatRequest):
    """
    Full pipeline as an async generator of SSE-formatted strings.

    Yields JSON-encoded SSE events.
    """

    def _event(data: dict) -> str:
        return f"data: {json.dumps(data)}\n\n"

    # ── 1. Session ────────────────────────────────────────────────────────────
    sess = session_store.get_or_create(req.session_id)

    # ── 2. Dataset ────────────────────────────────────────────────────────────
    try:
        if sess.dataset is None or sess.dataset_id != req.dataset_id:
            loaded = dataset_module.load(req.dataset_id)
            sess.dataset    = loaded
            sess.dataset_id = req.dataset_id
            sess.column_index = None   # Force index rebuild for new dataset
    except FileNotFoundError:
        yield _event({"type": "error", "content": f"Dataset '{req.dataset_id}' not found in /uploads/."})
        yield _event({"type": "done"})
        return
    except Exception as exc:
        logger.exception(f"Dataset load error: {exc}")
        yield _event({"type": "error", "content": f"Failed to load dataset: {exc}"})
        yield _event({"type": "done"})
        return

    loaded = sess.dataset

    # ── 3. Build / reuse RAG column index ────────────────────────────────────
    if sess.column_index is None:
        sess.column_index = await ColumnIndex.build(loaded.schema)

    # ── 4. Classify intent ────────────────────────────────────────────────────
    intent = await classify(req.question)
    logger.info(f"[{req.session_id}] Intent: {intent.value} | Q: {req.question[:80]!r}")

    # ── 5. RAG — retrieve relevant columns ────────────────────────────────────
    relevant_cols = await retrieve(sess.column_index, req.question)
    logger.info(f"[{req.session_id}] RAG retrieved {len(relevant_cols)} columns: "
                f"{[c.name for c in relevant_cols]}")

    # ── 6. SQL generation + validation + execution ────────────────────────────
    query_results: list[QueryResult] = []
    sql_executed:  list[str]         = []

    needs_sql = intent in (IntentType.data_query, IntentType.analytical)

    if needs_sql:
        # Generate SQL (may be a plan with multiple queries for analytical)
        sql_plan = await generate_sql(req.question, relevant_cols, intent)

        for item in sql_plan:
            raw_sql      = item["sql"]
            sub_question = item["sub_question"]

            # Validate
            try:
                safe_sql = validate(raw_sql)
            except ValidationError as exc:
                logger.warning(f"SQL validation failed: {exc}")
                yield _event({
                    "type":    "error",
                    "content": f"Generated query was unsafe and was blocked: {exc}",
                })
                yield _event({"type": "done"})
                return

            # Execute
            result = execute(loaded.conn, safe_sql, sub_question)
            query_results.append(result)
            sql_executed.append(safe_sql)

            if result.error:
                logger.warning(f"Query error: {result.error}")

    # ── 7. Build prompt ───────────────────────────────────────────────────────
    data_context = results_to_context(query_results) if query_results else None

    messages = build_prompt(
        question=req.question,
        dataset_id=req.dataset_id,
        total_rows=len(loaded.df),
        total_cols=len(loaded.schema),
        relevant_cols=relevant_cols,
        history=sess.get_history_window(),
        data_context=data_context,
        intent=intent,
    )

    # ── 8. Stream answer ──────────────────────────────────────────────────────
    # Send metadata before streaming starts
    yield _event({
        "type":         "meta",
        "intent":       intent.value,
        "sql":          sql_executed[0] if sql_executed else None,
        "columns_used": [c.name for c in relevant_cols],
        "rows_returned": query_results[0].total_rows if query_results else None,
    })

    full_answer = ""
    try:
        async for token in stream_chat(messages):
            full_answer += token
            yield _event({"type": "token", "content": token})
    except Exception as exc:
        logger.error(f"Stream error: {exc}")
        yield _event({"type": "error", "content": f"Streaming failed: {exc}"})
        yield _event({"type": "done"})
        return

    # ── 9. Store in session history ───────────────────────────────────────────
    sess.add_message(MessageRole.user,      req.question)
    sess.add_message(MessageRole.assistant, full_answer)

    yield _event({"type": "done"})


# ═════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=config.HOST,
        port=config.PORT,
        reload=True,
        log_level="info",
    )