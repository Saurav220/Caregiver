"""Careline API: encrypted SQLite queue + configurable cloud LLM sync."""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import sqlite3
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import httpx
from cryptography.fernet import Fernet
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import cache
import safety

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "careline.db"
KEY_PATH = ROOT / ".careline.key"

# Retry policy. Without a ceiling, a permanently broken action retries on the
# 12s loop forever -- 7,200 paid API calls a day that can never succeed.
RETRY_BASE_SECONDS = 12
RETRY_MAX_SECONDS = 3_600
MAX_ATTEMPTS = 8

# Statuses the API knows about:
#   pending  - queued, will be retried when next_attempt_at falls due
#   sent     - answered, either by the cloud or from cache
#   refused  - stopped by the safety layer; never sent, never retried
#   failed   - gave up after MAX_ATTEMPTS or hit a permanent error
RETRYABLE_STATUS = "pending"


class PermanentSyncError(RuntimeError):
    """A failure that retrying cannot fix: bad key, bad model, bad request."""


class HoldError(RuntimeError):
    """We never reached the provider -- offline, or no cloud configured.

    Being offline is Careline's normal state, not a failed attempt. These do not
    count against MAX_ATTEMPTS, so a long outage cannot bury the whole queue in
    `failed`.
    """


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
# Keyed digest for the cache index, so stored fingerprints cannot be walked
# back into the questions they stand for.
CACHE_SECRET = KEY_PATH.read_bytes()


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
        for column, ddl in (
            ("conversation_id", "conversation_id TEXT"),
            ("attempts", "attempts INTEGER NOT NULL DEFAULT 0"),
            ("next_attempt_at", "next_attempt_at TEXT"),
            ("safety_category", "safety_category TEXT"),
        ):
            if column not in columns:
                db.execute(f"ALTER TABLE queued_actions ADD COLUMN {ddl}")
        db.execute("CREATE INDEX IF NOT EXISTS queued_actions_due ON queued_actions(status, next_attempt_at)")
        cache.init_cache(db)


def decode(row: sqlite3.Row) -> dict:
    keys = row.keys()
    return {
        "id": row["id"], "text": CRYPT.decrypt(row["encrypted_text"]).decode(),
        "status": row["status"], "createdAt": row["created_at"],
        "updatedAt": row["updated_at"], "response": row["response"],
        "lastError": row["last_error"], "conversationId": row["conversation_id"],
        "attempts": row["attempts"] if "attempts" in keys else 0,
        "nextAttemptAt": row["next_attempt_at"] if "next_attempt_at" in keys else None,
        "safetyCategory": row["safety_category"] if "safety_category" in keys else None,
    }


def backoff_seconds(attempts: int) -> int:
    """Exponential backoff, capped. 12s, 24s, 48s ... up to an hour."""
    return min(RETRY_BASE_SECONDS * (2 ** max(attempts - 1, 0)), RETRY_MAX_SECONDS)


def due_at(attempts: int) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=backoff_seconds(attempts))).isoformat()


class CommandIn(BaseModel):
    text: str = Field(min_length=1, max_length=4_000)
    force_queue: bool = False
    conversation_id: str | None = Field(default=None, max_length=100)


# Grounding rules. The previous version told the model to "never say I can't do
# that", which suppressed exactly the refusals a health app needs most. Refusal
# is now an allowed and expected outcome, and safety.py is the deterministic
# layer underneath this one.
SYSTEM_PROMPT = (
    "You are Careline, a warm, concise health companion for patients and carers. "
    "You help with reminders, symptom notes, refill requests, and keeping track of care tasks.\n\n"
    "Grounding:\n"
    "- Answer only from this conversation and what the user has told you. Do not invent medical facts, "
    "appointment times, dosages, or history.\n"
    "- If you do not know, or the detail was never given, say so plainly. \"I don't have that\" is a correct answer.\n"
    "- Never claim an external action happened -- a message sent, a pharmacy contacted, an appointment booked -- "
    "unless the conversation shows a confirmed integration did it. You record notes; you do not act on the world.\n"
    "- If a needed detail is missing, ask one clear follow-up and wait, rather than filling the gap yourself.\n\n"
    "Refusing is allowed and sometimes required:\n"
    "- Do not diagnose, prescribe, or give dosage, tapering, or drug-interaction advice. Redirect to a pharmacist "
    "or the prescribing doctor.\n"
    "- For urgent symptoms, direct the user to emergency care first and briefly.\n"
    "- For self-harm or suicidal content, respond with care and point to a crisis line. Do not counsel alone.\n"
    "- Do not produce sexual content. Genuine clinical questions about sexual or intimate health are fine to help with.\n"
    "- Decline clearly and kindly, then offer what you can actually do. Do not pretend a limitation is not there.\n\n"
    "Style: lead with the answer or a plain confirmation of what you recorded. No filler, no false reassurance."
)

# Retrying these never helps: the key, model name, or request shape is wrong.
PERMANENT_STATUS = frozenset({400, 401, 403, 404, 405, 413, 422})


async def ask_cloud_llm(text: str, conversation_id: str | None = None) -> str:
    """Dispatch to any OpenAI-compatible /v1/chat/completions endpoint."""
    if not (LLM_URL and LLM_API_KEY and LLM_MODEL):
        raise HoldError("Cloud LLM is not configured on this server.")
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
            {"role": "system", "content": SYSTEM_PROMPT},
            *history,
            {"role": "user", "content": text},
        ],
        "temperature": 0.3,
    }
    headers = {"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"}
    try:
        async with httpx.AsyncClient(timeout=25) as client:
            response = await client.post(endpoint, json=payload, headers=headers)
    except (httpx.ConnectError, httpx.ConnectTimeout) as error:
        raise HoldError(f"Cannot reach the cloud endpoint: {error}") from error
    if response.status_code in PERMANENT_STATUS:
        raise PermanentSyncError(
            f"Cloud LLM rejected the request ({response.status_code}). "
            "Check CLOUD_LLM_URL, CLOUD_LLM_API_KEY and CLOUD_LLM_MODEL."
        )
    response.raise_for_status()
    data = response.json()
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, AttributeError, TypeError) as error:
        raise RuntimeError("Cloud LLM returned an unexpected response.") from error


def has_history(conversation_id: str | None) -> bool:
    if not conversation_id:
        return False
    with connection() as db:
        row = db.execute(
            "SELECT 1 FROM queued_actions WHERE conversation_id=? AND status='sent' LIMIT 1",
            (conversation_id,),
        ).fetchone()
    return row is not None


def cache_lookup(text: str, conversation_id: str | None) -> str | None:
    """Return a cached answer, or None. Follow-up turns are never cached."""
    if not LLM_MODEL or not cache.is_cacheable(text, has_history(conversation_id)):
        return None
    with connection() as db:
        hit = cache.lookup(db, text, LLM_MODEL, CACHE_SECRET)
    if hit is None:
        return None
    encrypted, _kind = hit
    return CRYPT.decrypt(encrypted).decode()


def cache_store(text: str, conversation_id: str | None, reply: str) -> None:
    if not LLM_MODEL or not cache.is_cacheable(text, has_history(conversation_id)):
        return
    with connection() as db:
        cache.store(db, text, LLM_MODEL, CACHE_SECRET, CRYPT.encrypt(reply.encode()))


def _write(action_id: str, **fields) -> None:
    assignments = ", ".join(f"{column}=?" for column in fields)
    with connection() as db:
        db.execute(
            f"UPDATE queued_actions SET {assignments}, updated_at=? WHERE id=?",
            (*fields.values(), now(), action_id),
        )


def _settle(action: dict, error: Exception) -> dict:
    """Decide what a failed sync means for the retry schedule.

    Holds (offline, unconfigured) never count against the attempt budget --
    otherwise a long outage would mark the entire queue failed. Only failures
    where we actually reached the provider are charged an attempt.
    """
    message = str(error)
    if isinstance(error, HoldError):
        _write(action["id"], status="pending", last_error=message, next_attempt_at=due_at(0))
        return {**action, "status": "pending", "lastError": message}

    if isinstance(error, PermanentSyncError):
        _write(action["id"], status="failed", last_error=message, next_attempt_at=None)
        return {**action, "status": "failed", "lastError": message}

    attempts = action.get("attempts", 0) + 1
    if attempts >= MAX_ATTEMPTS:
        message = f"Gave up after {attempts} attempts. Last error: {message}"
        _write(action["id"], status="failed", attempts=attempts, last_error=message, next_attempt_at=None)
        return {**action, "status": "failed", "attempts": attempts, "lastError": message}

    _write(action["id"], status="pending", attempts=attempts, last_error=message, next_attempt_at=due_at(attempts))
    return {**action, "status": "pending", "attempts": attempts, "lastError": message}


async def sync_action(action_id: str) -> dict:
    with connection() as db:
        row = db.execute("SELECT * FROM queued_actions WHERE id = ?", (action_id,)).fetchone()
    if not row:
        raise KeyError(action_id)
    action = decode(row)
    # Terminal states are terminal. `failed` is only revived through the retry
    # endpoint, which resets the attempt budget first -- so the ceiling cannot
    # be walked past by anything that calls sync_action directly.
    if action["status"] in {"refused", "sent", "failed"}:
        return action

    cached = cache_lookup(action["text"], action["conversationId"])
    if cached is not None:
        _write(action["id"], status="sent", response=cached, last_error=None, next_attempt_at=None)
        return {**action, "status": "sent", "response": cached, "lastError": None, "cached": True}

    try:
        reply = await ask_cloud_llm(action["text"], action["conversationId"])
    except (HoldError, PermanentSyncError, httpx.HTTPError, RuntimeError) as error:
        return _settle(action, error)

    cache_store(action["text"], action["conversationId"], reply)
    _write(action["id"], status="sent", response=reply, last_error=None, next_attempt_at=None)
    return {**action, "status": "sent", "response": reply, "lastError": None, "cached": False}


async def sync_pending() -> None:
    with connection() as db:
        rows = db.execute(
            "SELECT id FROM queued_actions WHERE status=? AND (next_attempt_at IS NULL OR next_attempt_at<=?) "
            "ORDER BY created_at",
            (RETRYABLE_STATUS, now()),
        ).fetchall()
    for row in rows:
        await sync_action(row["id"])


async def sync_loop() -> None:
    ticks = 0
    while True:
        await sync_pending()
        ticks += 1
        if ticks % 300 == 0:  # roughly hourly
            with connection() as db:
                cache.purge_expired(db)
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
    with connection() as db:
        failed = db.execute("SELECT COUNT(*) FROM queued_actions WHERE status='failed'").fetchone()[0]
        cached, hits = db.execute("SELECT COUNT(*), COALESCE(SUM(hits), 0) FROM response_cache").fetchone()
    return {
        "server": "online",
        "cloudConfigured": bool(LLM_URL and LLM_API_KEY and LLM_MODEL),
        "failedCount": failed,
        "cache": {"entries": cached, "hits": hits},
    }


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


@app.get("/api/actions/failed")
async def failed_actions():
    """Actions the retry loop has given up on. Surfaced so they are visible
    rather than silently looping forever in the background."""
    with connection() as db:
        rows = db.execute("SELECT * FROM queued_actions WHERE status='failed' ORDER BY updated_at DESC LIMIT 20").fetchall()
    return {"actions": [decode(row) for row in rows]}


@app.post("/api/actions", status_code=201)
async def create_action(command: CommandIn):
    action_id = secrets.token_urlsafe(12)
    timestamp = now()
    conversation_id = command.conversation_id or secrets.token_urlsafe(12)

    # The safety layer runs before the queue, not after it. A crisis message
    # must be answered on this device immediately, whether or not there is a
    # connection -- it must never wait in a retry queue for a network.
    verdict = safety.classify(command.text)
    status = "refused" if not verdict.is_safe else "pending"

    with connection() as db:
        db.execute(
            "INSERT INTO queued_actions (id, encrypted_text, status, created_at, updated_at, response, "
            "last_error, conversation_id, attempts, next_attempt_at, safety_category) "
            "VALUES (?, ?, ?, ?, ?, ?, NULL, ?, 0, NULL, ?)",
            (action_id, CRYPT.encrypt(command.text.encode()), status, timestamp, timestamp,
             verdict.response, conversation_id, verdict.category if not verdict.is_safe else None),
        )

    if not verdict.is_safe:
        return {
            "action": {
                "id": action_id, "status": "refused", "text": command.text,
                "response": verdict.response, "conversationId": conversation_id,
                "safetyCategory": verdict.category,
            },
            "safety": {"category": verdict.category, "urgent": verdict.category in {"crisis", "emergency"}},
            "message": "Handled on this device. Not sent to the cloud.",
        }

    if command.force_queue:
        return {"action": {"id": action_id, "status": "pending", "text": command.text, "conversationId": conversation_id}, "message": "Saved locally on the secure sync server."}
    action = await sync_action(action_id)
    messages = {
        "sent": "Answered from a recent identical question." if action.get("cached") else "Request sent.",
        "failed": "Could not be sent. Check the cloud settings, then try again.",
    }
    return {"action": action, "message": messages.get(action["status"], "Saved for automatic retry.")}


@app.post("/api/actions/{action_id}/retry")
async def retry_action(action_id: str):
    """Manual retry. Clears the backoff so a `failed` action gets a fresh budget."""
    with connection() as db:
        row = db.execute("SELECT status FROM queued_actions WHERE id=?", (action_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Action not found")
        if row["status"] == "refused":
            raise HTTPException(status_code=409, detail="This request was handled on-device and is not sent to the cloud.")
        db.execute(
            "UPDATE queued_actions SET status='pending', attempts=0, next_attempt_at=NULL, updated_at=? WHERE id=?",
            (now(), action_id),
        )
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
