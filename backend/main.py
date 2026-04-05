import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # Load .env before anything reads os.environ

import asyncio
import json as json_mod

from fastapi import BackgroundTasks, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from config import CODE_EXTENSIONS, CORS_ORIGINS, DEFAULT_TOP_K, EMBEDDING_MODEL, TEXT_EXTENSIONS
from indexer.chunker import chunk_file
from indexer.embedder import Embedder
from indexer.store import VectorStore
from indexer.walker import walk_directory
from indexer.watcher import FileWatcher
from indexer.llm import build_rag_prompt, query_llm
from indexer.settings import get_settings, update_settings
from models.schemas import (
    AskRequest,
    AskResponse,
    BrowseResponse,
    ChunkResult,
    DirEntry,
    IndexRequest,
    IndexResponse,
    IndexStats,
    QueryRequest,
    QueryResponse,
    SettingsRequest,
    SettingsResponse,
)

logging.basicConfig(level=logging.INFO, stream=sys.stdout)
logger = logging.getLogger(__name__)

app = FastAPI(title="IntelliAgent Knowledge Base", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
embedder = Embedder()
store = VectorStore(dimension=embedder.dimension)
current_folder: str | None = None
files_indexed_count = 0


def _detect_language(file_path: str) -> str | None:
    suffix = Path(file_path).suffix.lower()
    if suffix in CODE_EXTENSIONS:
        return CODE_EXTENSIONS[suffix]
    if suffix in TEXT_EXTENSIONS:
        return "text"
    return None


def _reindex_file(file_path: str) -> None:
    """Re-index a single changed file."""
    global files_indexed_count

    lang = _detect_language(file_path)
    if lang is None:
        return

    store.remove_by_file(file_path)

    p = Path(file_path)
    if not p.exists():
        return

    chunks = chunk_file(p, lang)
    if not chunks:
        return

    texts = [c.text for c in chunks]
    embeddings = embedder.embed(texts)
    store.add(embeddings, chunks)
    logger.info("Re-indexed %s: %d chunks", file_path, len(chunks))


def _remove_file(file_path: str) -> None:
    """Remove a deleted file from the index."""
    removed = store.remove_by_file(file_path)
    if removed:
        logger.info("Removed %d chunks for deleted file: %s", removed, file_path)


watcher = FileWatcher(on_file_changed=_reindex_file, on_file_deleted=_remove_file)


def _run_indexing(folder_path: str) -> None:
    """Full indexing pipeline — runs in background."""
    global current_folder, files_indexed_count

    folder = Path(folder_path)
    logger.info("Starting indexing of %s", folder)

    store.clear()

    _tree, indexable_files = walk_directory(folder)
    all_chunks = []

    for file_path, lang in indexable_files:
        chunks = chunk_file(file_path, lang)
        all_chunks.extend(chunks)

    if all_chunks:
        texts = [c.text for c in all_chunks]
        embeddings = embedder.embed(texts)
        store.add(embeddings, all_chunks)

    files_indexed_count = len(indexable_files)
    current_folder = folder_path

    store.save()

    watcher.start(folder)

    logger.info(
        "Indexing complete: %d files, %d chunks",
        files_indexed_count,
        store.total_chunks,
    )


@app.post("/api/index", response_model=IndexResponse)
async def index_folder(req: IndexRequest, background_tasks: BackgroundTasks):
    folder = Path(req.folder_path)
    if not folder.is_dir():
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail=f"Not a valid directory: {req.folder_path}")

    tree, indexable_files = walk_directory(folder)

    background_tasks.add_task(_run_indexing, req.folder_path)

    return IndexResponse(
        status="indexing_started",
        folder_path=req.folder_path,
        files_indexed=len(indexable_files),
        total_chunks=0,  # Will be populated asynchronously
        tree=tree,
    )


@app.post("/api/query", response_model=QueryResponse)
async def query_knowledge_base(req: QueryRequest):
    query_vec = embedder.embed_query(req.question)
    raw_results = store.search(query_vec, req.top_k)

    results = [
        ChunkResult(
            text=meta["text"],
            file_path=meta["file_path"],
            language=meta["language"],
            node_type=meta["node_type"],
            name=meta["name"],
            start_line=meta["start_line"],
            end_line=meta["end_line"],
            score=score,
        )
        for meta, score in raw_results
    ]

    return QueryResponse(results=results, total_chunks_searched=store.total_chunks)


@app.get("/api/tree")
async def get_file_tree():
    if current_folder is None:
        return {"tree": []}
    tree, _ = walk_directory(Path(current_folder))
    return {"tree": tree}


@app.get("/api/browse", response_model=BrowseResponse)
async def browse_directory(path: str = ""):
    """List directories at a given path for the folder picker autocomplete."""
    import platform

    # Default to drives on Windows, root on Unix
    if not path:
        if platform.system() == "Windows":
            import string
            entries = []
            for letter in string.ascii_uppercase:
                drive = Path(f"{letter}:\\")
                if drive.exists():
                    entries.append(DirEntry(name=f"{letter}:\\", path=str(drive), is_dir=True))
            return BrowseResponse(entries=entries, current_path="")
        else:
            path = "/"

    target = Path(path)
    if not target.is_dir():
        # Try parent directory and filter by prefix
        parent = target.parent
        prefix = target.name.lower()
        if parent.is_dir():
            entries = []
            try:
                for item in sorted(parent.iterdir(), key=lambda p: p.name.lower()):
                    if item.is_dir() and item.name.lower().startswith(prefix) and not item.name.startswith("."):
                        entries.append(DirEntry(name=item.name, path=str(item), is_dir=True))
            except PermissionError:
                pass
            return BrowseResponse(entries=entries[:20], current_path=str(parent))
        return BrowseResponse(entries=[], current_path=path)

    entries = []
    try:
        for item in sorted(target.iterdir(), key=lambda p: p.name.lower()):
            if item.name.startswith("."):
                continue
            if item.is_dir():
                entries.append(DirEntry(name=item.name, path=str(item), is_dir=True))
    except PermissionError:
        pass

    return BrowseResponse(entries=entries[:30], current_path=str(target))


@app.get("/api/status", response_model=IndexStats)
async def get_status():
    return IndexStats(
        folder_path=current_folder,
        files_indexed=files_indexed_count,
        total_chunks=store.total_chunks,
        embedding_model=EMBEDDING_MODEL,
        watcher_active=watcher.is_active,
    )


@app.get("/api/settings", response_model=SettingsResponse)
async def get_settings_endpoint():
    s = get_settings()
    return SettingsResponse(
        llm_provider=s["llm_provider"],
        gemini_api_key=_mask_key(s["gemini_api_key"]),
        gemini_model=s["gemini_model"],
        claude_api_key=_mask_key(s["claude_api_key"]),
        claude_model=s["claude_model"],
        ollama_url=s["ollama_url"],
        ollama_model=s["ollama_model"],
    )


@app.put("/api/settings", response_model=SettingsResponse)
async def update_settings_endpoint(req: SettingsRequest):
    updates = {k: v for k, v in req.model_dump().items() if v is not None}
    # Don't overwrite key with masked value
    for key_field in ("gemini_api_key", "claude_api_key"):
        val = updates.get(key_field, "")
        if val and val.startswith("****"):
            del updates[key_field]
    s = update_settings(updates)
    return SettingsResponse(
        llm_provider=s["llm_provider"],
        gemini_api_key=_mask_key(s["gemini_api_key"]),
        gemini_model=s["gemini_model"],
        claude_api_key=_mask_key(s["claude_api_key"]),
        claude_model=s["claude_model"],
        ollama_url=s["ollama_url"],
        ollama_model=s["ollama_model"],
    )


@app.post("/api/ask", response_model=AskResponse)
async def ask_with_llm(req: AskRequest):
    """RAG + LLM: retrieve relevant chunks, sanitize secrets, then ask the LLM."""
    from indexer.sanitizer import sanitize_chunks, sanitize_text

    # Sanitize the user question itself
    clean_question = sanitize_text(req.question)
    if clean_question.masked_count > 0:
        logger.warning("Masked %d sensitive values in user question", clean_question.masked_count)

    query_vec = embedder.embed_query(req.question)  # Use original for embedding accuracy
    raw_results = store.search(query_vec, req.top_k)

    chunks = [meta for meta, _score in raw_results]

    # Sanitize retrieved code chunks before sending to LLM
    sanitized_chunks = sanitize_chunks(chunks)
    prompt = build_rag_prompt(clean_question.cleaned_text, sanitized_chunks)

    s = get_settings()
    provider = s["llm_provider"]

    try:
        llm_resp = await query_llm(
            prompt=prompt,
            provider=provider,
            api_key=s.get(f"{provider}_api_key", ""),
            model=s.get(f"{provider}_model", ""),
            ollama_url=s.get("ollama_url", "http://localhost:11434"),
        )
    except Exception as e:
        logger.exception("LLM query failed")
        from fastapi import HTTPException
        raise HTTPException(status_code=502, detail=f"LLM query failed: {e}")

    # Return original (unsanitized) sources to the user — they own the code
    # Only the LLM never sees the raw secrets
    chunk_results = [
        ChunkResult(
            text=meta["text"],
            file_path=meta["file_path"],
            language=meta["language"],
            node_type=meta["node_type"],
            name=meta["name"],
            start_line=meta["start_line"],
            end_line=meta["end_line"],
            score=score,
        )
        for meta, score in raw_results
    ]

    return AskResponse(
        answer=llm_resp.answer,
        model=llm_resp.model,
        provider=llm_resp.provider,
        sources=chunk_results,
    )


def _mask_key(key: str) -> str:
    if not key or len(key) < 8:
        return key
    return key[:4] + "****" + key[-4:]


# ---------------------------------------------------------------------------
# Audio Pipeline + WebSocket
# ---------------------------------------------------------------------------

from audio.pipeline import AudioPipeline
from audio.transcript_store import TranscriptStore
from audio.meeting_intel import MeetingIntelligenceLoop

audio_pipeline = AudioPipeline()
transcript_store = TranscriptStore()
intel_loop = MeetingIntelligenceLoop()

# Track connected WebSocket clients
_ws_clients: set[WebSocket] = set()
_ws_intel_clients: set[WebSocket] = set()

_current_session_id: str | None = None
_starting_lock = False  # Prevent duplicate start calls


@app.post("/api/audio/start")
async def start_audio(device: int | None = None):
    """Start the audio capture + ASR + diarization pipeline."""
    global _starting_lock
    try:
        current = audio_pipeline.state.value
        logger.info("Audio start requested, current state: %s, lock: %s", current, _starting_lock)
        if current in ("recording", "starting") or _starting_lock:
            return {"status": current or "starting", **audio_pipeline.get_status()}

        _starting_lock = True
        asyncio.create_task(_start_pipeline_background(device))

        return {"status": "starting", "message": "Models loading... poll /api/audio/status for progress."}
    except Exception as e:
        _starting_lock = False
        logger.exception("Error in start_audio endpoint")
        return {"status": "error", "detail": str(e)}


async def _start_pipeline_background(device: int | None = None) -> None:
    """Background task to start pipeline without blocking the HTTP response."""
    global _current_session_id, _starting_lock
    try:
        await audio_pipeline.start(device=device)

        # Start transcript session
        from datetime import datetime
        _current_session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        transcript_store.start_session(_current_session_id)

        # Start broadcast + intelligence loops
        asyncio.create_task(_broadcast_loop())
        await intel_loop.start(
            get_entries=lambda: transcript_store.active_session.entries if transcript_store.active_session else [],
            on_update=_on_intel_update,
        )

        logger.info("Audio pipeline fully started, session: %s", _current_session_id)
    except Exception:
        logger.exception("Failed to start audio pipeline")
    finally:
        _starting_lock = False


async def _on_intel_update(summary: str, action_items: list[dict]) -> None:
    """Called by MeetingIntelligenceLoop when summary/actions are updated."""
    transcript_store.update_summary(summary)
    transcript_store.update_action_items(action_items)

    # Broadcast to inference WebSocket clients
    message = json_mod.dumps({
        "type": "intel_update",
        "summary": summary,
        "actionItems": [
            {"id": f"a{i}", "text": item["text"], "assignee": item.get("assignee"), "completed": item.get("completed", False)}
            for i, item in enumerate(action_items)
        ],
    })

    disconnected = set()
    for ws in _ws_intel_clients:
        try:
            await ws.send_text(message)
        except Exception:
            disconnected.add(ws)
    _ws_intel_clients.difference_update(disconnected)


@app.post("/api/audio/stop")
async def stop_audio():
    """Stop the audio pipeline and finalize the transcript session."""
    global _starting_lock
    _starting_lock = False
    await intel_loop.stop()
    await audio_pipeline.stop()
    session = transcript_store.end_session()
    return {
        "status": "stopped",
        "session_id": session.session_id if session else None,
        "entry_count": len(session.entries) if session else 0,
    }


@app.get("/api/audio/status")
async def audio_status():
    """Get audio pipeline status."""
    from audio.capture import AudioCapture
    session = transcript_store.active_session
    return {
        **audio_pipeline.get_status(),
        "session_id": _current_session_id,
        "transcript_entries": len(session.entries) if session else 0,
        "has_summary": bool(session and session.summary),
        "devices": AudioCapture.list_devices(),
    }


# --- Transcript session endpoints ---

@app.get("/api/transcripts")
async def list_transcripts():
    """List all saved transcript sessions."""
    return {"sessions": transcript_store.list_sessions()}


@app.get("/api/transcripts/{session_id}")
async def get_transcript(session_id: str):
    """Get a full transcript session."""
    session = transcript_store.get_session(session_id)
    if session is None:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Session not found")
    from dataclasses import asdict
    return asdict(session)


@app.get("/api/transcripts/{session_id}/export")
async def export_transcript(session_id: str, fmt: str = "txt"):
    """Export a transcript session as text or JSON."""
    from fastapi.responses import PlainTextResponse
    content = transcript_store.export_session(session_id, fmt)
    if not content:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Session not found")
    media = "application/json" if fmt == "json" else "text/plain"
    return PlainTextResponse(content=content, media_type=media)


@app.delete("/api/transcripts/{session_id}")
async def delete_transcript(session_id: str):
    """Delete a saved transcript session."""
    deleted = transcript_store.delete_session(session_id)
    if not deleted:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Session not found")
    return {"status": "deleted"}


@app.get("/api/transcripts/active/intel")
async def get_active_intel():
    """Get the current meeting intelligence (summary + action items) for the active session."""
    session = transcript_store.active_session
    if session is None:
        return {"summary": "", "action_items": [], "entry_count": 0}
    return {
        "summary": session.summary,
        "action_items": session.action_items,
        "entry_count": len(session.entries),
    }


# --- WebSocket endpoints ---

@app.websocket("/ws/transcript")
async def websocket_transcript(websocket: WebSocket):
    """WebSocket for real-time transcript entries."""
    await websocket.accept()
    _ws_clients.add(websocket)
    logger.info("Transcript WS client connected (%d total)", len(_ws_clients))

    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        _ws_clients.discard(websocket)
        logger.info("Transcript WS client disconnected (%d remaining)", len(_ws_clients))


@app.websocket("/ws/inference")
async def websocket_inference(websocket: WebSocket):
    """WebSocket for real-time meeting intelligence updates (summary, action items)."""
    await websocket.accept()
    _ws_intel_clients.add(websocket)
    logger.info("Inference WS client connected (%d total)", len(_ws_intel_clients))

    # Send current state immediately
    session = transcript_store.active_session
    if session and session.summary:
        await websocket.send_text(json_mod.dumps({
            "type": "intel_update",
            "summary": session.summary,
            "actionItems": [
                {"id": f"a{i}", "text": item["text"], "assignee": item.get("assignee"), "completed": item.get("completed", False)}
                for i, item in enumerate(session.action_items)
            ],
        }))

    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        _ws_intel_clients.discard(websocket)
        logger.info("Inference WS client disconnected (%d remaining)", len(_ws_intel_clients))


async def _broadcast_loop():
    """Read from pipeline queue and broadcast transcript entries."""
    while audio_pipeline.state.value == "recording":
        try:
            entry = await asyncio.wait_for(audio_pipeline.queue.get(), timeout=1.0)
        except asyncio.TimeoutError:
            continue

        entry_dict = {
            "id": entry.id,
            "speaker": entry.speaker,
            "speakerIndex": entry.speaker_index,
            "timestamp": entry.timestamp,
            "text": entry.text,
        }

        # Store in transcript session
        transcript_store.append_entry(entry_dict)

        # Broadcast to WebSocket clients
        message = json_mod.dumps(entry_dict)
        disconnected = set()
        for ws in _ws_clients:
            try:
                await ws.send_text(message)
            except Exception:
                disconnected.add(ws)
        _ws_clients.difference_update(disconnected)

    logger.info("Broadcast loop ended")
