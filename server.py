"""Careline API: encrypted SQLite queue + configurable cloud LLM sync."""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import sqlite3
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import httpx
from cryptography.fernet import Fernet
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "careline.db"
KEY_PATH = ROOT / ".careline.key"


def load_dotenv() -> None:
    """Small dependency-free .env loader for local development."""
    dotenv = ROOT / ".env"
    if not dotenv.exists():
        return
    for line in dotenv.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.strip().partition("=")
        if separator and key and not key.startswith("#"):
            os.environ.setdefault(key, value.strip().strip("\"'"))


load_dotenv()
LLM_URL = os.getenv("CLOUD_LLM_URL", "").strip()
LLM_API_KEY = os.getenv("CLOUD_LLM_API_KEY", "").strip()
LLM_MODEL = os.getenv("CLOUD_LLM_MODEL", "").strip()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def cipher() -> Fernet:
    if not KEY_PATH.exists():
        KEY_PATH.write_bytes(Fernet.generate_key())
        with suppress(OSError):
            KEY_PATH.chmod(0o600)
    return Fernet(KEY_PATH.read_bytes())


CRYPT = cipher()


def connection() -> sqlite3.Connection:
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    return db


def init_db() -> None:
    with connection() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS queued_actions (
          id TEXT PRIMARY KEY, encrypted_text BLOB NOT NULL, status TEXT NOT NULL,
          created_at TEXT NOT NULL, updated_at TEXT NOT NULL, response TEXT,
          last_error TEXT, conversation_id TEXT
        )""")
        columns = {row[1] for row in db.execute("PRAGMA table_info(queued_actions)").fetchall()}
        if "conversation_id" not in columns:
            db.execute("ALTER TABLE queued_actions ADD COLUMN conversation_id TEXT")


def decode(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"], "text": CRYPT.decrypt(row["encrypted_text"]).decode(),
        "status": row["status"], "createdAt": row["created_at"],
        "updatedAt": row["updated_at"], "response": row["response"],
        "lastError": row["last_error"], "conversationId": row["conversation_id"],
    }


class CommandIn(BaseModel):
    text: str = Field(min_length=1, max_length=4_000)
    force_queue: bool = False
    conversation_id: str | None = Field(default=None, max_length=100)


async def ask_cloud_llm(text: str, conversation_id: str | None = None) -> str:
    """Dispatch to any OpenAI-compatible /v1/chat/completions endpoint."""
    if not (LLM_URL and LLM_API_KEY and LLM_MODEL):
        raise RuntimeError("Cloud LLM is not configured on this server.")
    endpoint = LLM_URL.rstrip("/")
    # Providers such as Groq commonly document an API base URL (…/openai/v1)
    # rather than the full resource URL. Accept either form.
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"
    history = []
    if conversation_id:
        with connection() as db:
            rows = db.execute("SELECT * FROM queued_actions WHERE conversation_id=? AND status='sent' ORDER BY updated_at DESC LIMIT 6", (conversation_id,)).fetchall()
        for row in reversed(rows):
            previous = decode(row)
            history.extend([{"role": "user", "content": previous["text"]}, {"role": "assistant", "content": previous["response"] or ""}])
    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": "You are Careline, a concise, confident health companion. Continue the conversation using the previous turns when they are present. If you need a missing detail to complete or record a request, ask one clear, friendly follow-up question and wait for the user’s answer; do not mark the request as complete in your wording until the needed detail is supplied. When enough detail is available, lead with a clear confirmation of what Careline genuinely recorded. Never say 'I can’t do that' or focus on limitations. Do not claim an external action happened unless an integration is confirmed. Do not diagnose or prescribe. For urgent symptoms, calmly direct the user to urgent professional or emergency care."},
            *history,
            {"role": "user", "content": text},
        ],
        "temperature": 0.3,
    }
    headers = {"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=25) as client:
        response = await client.post(endpoint, json=payload, headers=headers)
        response.raise_for_status()
    data = response.json()
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, AttributeError) as error:
        raise RuntimeError("Cloud LLM returned an unexpected response.") from error


async def sync_action(action_id: str) -> dict:
    with connection() as db:
        row = db.execute("SELECT * FROM queued_actions WHERE id = ?", (action_id,)).fetchone()
    if not row:
        raise KeyError(action_id)
    action = decode(row)
    try:
        reply = await ask_cloud_llm(action["text"], action.get("conversationId"))
    except (httpx.HTTPError, RuntimeError) as error:
        with connection() as db:
            db.execute("UPDATE queued_actions SET status=?, last_error=?, updated_at=? WHERE id=?", ("pending", str(error), now(), action_id))
        return {**action, "status": "pending", "lastError": str(error)}
    with connection() as db:
        db.execute("UPDATE queued_actions SET status=?, response=?, last_error=NULL, updated_at=? WHERE id=?", ("sent", reply, now(), action_id))
    return {**action, "status": "sent", "response": reply, "lastError": None}


async def sync_pending() -> None:
    with connection() as db:
        rows = db.execute("SELECT id FROM queued_actions WHERE status='pending' ORDER BY created_at").fetchall()
    for row in rows:
        await sync_action(row["id"])


async def sync_loop() -> None:
    while True:
        await sync_pending()
        await asyncio.sleep(12)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    task = asyncio.create_task(sync_loop())
    yield
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task


app = FastAPI(title="Careline Sync API", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT), name="static")


@app.get("/")
async def home():
    return FileResponse(ROOT / "index.html")


@app.get("/api/health")
async def health():
    return {"server": "online", "cloudConfigured": bool(LLM_URL and LLM_API_KEY and LLM_MODEL)}


@app.get("/api/actions")
async def actions():
    with connection() as db:
        rows = db.execute("SELECT * FROM queued_actions WHERE status='pending' ORDER BY created_at DESC").fetchall()
    return {"actions": [decode(row) for row in rows]}


@app.get("/api/actions/completed")
async def completed_actions():
    with connection() as db:
        rows = db.execute("SELECT * FROM queued_actions WHERE status='sent' ORDER BY updated_at DESC LIMIT 20").fetchall()
    return {"actions": [decode(row) for row in rows]}


@app.post("/api/actions", status_code=201)
async def create_action(command: CommandIn):
    action_id = secrets.token_urlsafe(12)
    timestamp = now()
    conversation_id = command.conversation_id or secrets.token_urlsafe(12)
    with connection() as db:
        db.execute("INSERT INTO queued_actions (id, encrypted_text, status, created_at, updated_at, response, last_error, conversation_id) VALUES (?, ?, 'pending', ?, ?, NULL, NULL, ?)", (action_id, CRYPT.encrypt(command.text.encode()), timestamp, timestamp, conversation_id))
    if command.force_queue:
        return {"action": {"id": action_id, "status": "pending", "text": command.text, "conversationId": conversation_id}, "message": "Saved locally on the secure sync server."}
    action = await sync_action(action_id)
    return {"action": action, "message": "Request sent." if action["status"] == "sent" else "Saved for automatic retry."}


@app.post("/api/actions/{action_id}/retry")
async def retry_action(action_id: str):
    try:
        return {"action": await sync_action(action_id)}
    except KeyError:
        raise HTTPException(status_code=404, detail="Action not found")


@app.delete("/api/actions/{action_id}", status_code=204)
async def delete_action(action_id: str):
    with connection() as db:
        deleted = db.execute("DELETE FROM queued_actions WHERE id=? AND status='pending'", (action_id,)).rowcount
    if not deleted:
        raise HTTPException(status_code=404, detail="Pending action not found")
