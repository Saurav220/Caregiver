"""Careline response cache: exact and near-duplicate question matching.

Careline re-answers the same handful of questions constantly ("when is her next
tablet", "when's the next tablet due"), and every one of those is a paid round
trip. This module catches repeats before the API call.

On "semantic": there is no embedding model here, on purpose. Adding one means a
second network dependency and a second bill, in an app whose premise is that
the connection drops. So matching is lexical -- normalise, stem lightly, drop
filler, then compare token sets by cosine. That catches reordering, filler
words, contractions, and plurals, which is where the real duplicate traffic
lives. It does not catch true paraphrase ("what time is the pill" vs "when do I
give the medication"). `_similarity` is the single place to swap in embeddings
if that trade changes.

Two correctness guards matter more than the hit rate:

* Only first-turn questions are cached. A follow-up like "and tomorrow?" means
  nothing without its history, so a cached answer would be wrong.
* Time-relative questions are never cached. "Has she taken it yet" must not be
  answered from an hour ago.
"""
from __future__ import annotations

import hashlib
import hmac
import math
import re
import sqlite3
from datetime import datetime, timedelta, timezone

SIMILARITY_THRESHOLD = 0.82
# Below this many content tokens, token overlap is too coarse to trust --
# "refill" and "reminder" are both one token. Exact matching still applies.
MIN_TOKENS_FOR_FUZZY = 3
TTL_HOURS = 24
# Cap the near-duplicate scan. Linear scan is fine at this size and keeps the
# lookup honest about its cost; past this, it needs a real index.
MAX_SCAN_ROWS = 300

CONTRACTIONS = {
    "whats": "what is", "what's": "what is", "whens": "when is", "when's": "when is",
    "hows": "how is", "how's": "how is", "shes": "she is", "she's": "she is",
    "hes": "he is", "he's": "he is", "im": "i am", "i'm": "i am",
    "dont": "do not", "don't": "do not", "cant": "can not", "can't": "can not",
    "wont": "will not", "won't": "will not", "isnt": "is not", "isn't": "is not",
    "shouldnt": "should not", "shouldn't": "should not", "its": "it is",
}

# Filler that carries no retrieval signal. Deliberately excludes negations
# ("not", "no", "never") -- dropping those would collapse a question and its
# opposite into the same cache key.
STOPWORDS = frozenset("""
a an the is are was were be been being am do does did doing have has had having
i me my we our you your she her he him his they them their it this that these
those to of in on at for with about please can could would should will shall
and or as by from up out so just really very much thanks thank hey hi hello ok
okay careline tell ask
""".split())

# Anything relative to "now". A cached answer to these is a wrong answer.
TIME_RELATIVE = frozenset("""
now today tonight tomorrow yesterday currently already yet soon later
morning afternoon evening tonight next last upcoming due overdue
""".split())

_WORD = re.compile(r"[a-z0-9]+")


def _stem(token: str) -> str:
    """Crude suffix stripping. Enough to fuse tablet/tablets, remind/reminder."""
    for suffix in ("ing", "ers", "er", "ed", "es", "s"):
        if len(token) > len(suffix) + 2 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def normalize(text: str) -> str:
    lowered = text.lower().strip()
    for contraction, expansion in CONTRACTIONS.items():
        lowered = re.sub(rf"\b{re.escape(contraction)}\b", expansion, lowered)
    return " ".join(_WORD.findall(lowered))


def tokenize(text: str) -> frozenset[str]:
    return frozenset(
        _stem(word) for word in normalize(text).split() if word not in STOPWORDS
    )


def is_cacheable(text: str, has_history: bool) -> bool:
    """Whether this question may be served from, or written to, the cache."""
    if has_history:
        return False
    words = set(normalize(text).split())
    if words & TIME_RELATIVE:
        return False
    return bool(tokenize(text))


def _similarity(left: frozenset[str], right: frozenset[str]) -> float:
    """Cosine over token sets. The seam where embeddings would go."""
    if not left or not right:
        return 0.0
    return len(left & right) / math.sqrt(len(left) * len(right))


def fingerprint(text: str, model: str, secret: bytes) -> str:
    """Keyed digest of the normalized question.

    HMAC rather than a bare hash so the cache index cannot be dictionary
    attacked back into the plaintext questions it stands for.
    """
    payload = f"{model}\x00{normalize(text)}".encode()
    return hmac.new(secret, payload, hashlib.sha256).hexdigest()


def hashed_tokens(text: str, secret: bytes) -> frozenset[str]:
    """Keyed digest of each token, for the near-duplicate index.

    Cosine over token sets only ever tests tokens for equality, so hashing each
    one leaves the similarity score identical while keeping the stored index
    opaque. Storing the stemmed words in the clear would have put a searchable
    bag of words for every cached question next to a database whose whole point
    is that its contents are encrypted at rest.
    """
    return frozenset(
        hmac.new(secret, token.encode(), hashlib.sha256).hexdigest()[:16]
        for token in tokenize(text)
    )


def init_cache(db: sqlite3.Connection) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS response_cache (
      fingerprint TEXT PRIMARY KEY, tokens TEXT NOT NULL, model TEXT NOT NULL,
      encrypted_response BLOB NOT NULL, created_at TEXT NOT NULL, hits INTEGER NOT NULL DEFAULT 0
    )""")
    db.execute("CREATE INDEX IF NOT EXISTS response_cache_model ON response_cache(model, created_at DESC)")


def _fresh_cutoff() -> str:
    return (datetime.now(timezone.utc) - timedelta(hours=TTL_HOURS)).isoformat()


def lookup(db: sqlite3.Connection, text: str, model: str, secret: bytes) -> tuple[bytes, str] | None:
    """Return (encrypted_response, match_kind) for a hit, or None.

    Callers must check `is_cacheable` first; this does not re-check history.
    """
    cutoff = _fresh_cutoff()
    key = fingerprint(text, model, secret)
    row = db.execute(
        "SELECT encrypted_response FROM response_cache WHERE fingerprint=? AND created_at>=?",
        (key, cutoff),
    ).fetchone()
    if row:
        db.execute("UPDATE response_cache SET hits=hits+1 WHERE fingerprint=?", (key,))
        return row["encrypted_response"], "exact"

    tokens = hashed_tokens(text, secret)
    if len(tokens) < MIN_TOKENS_FOR_FUZZY:
        return None

    best: tuple[float, sqlite3.Row] | None = None
    rows = db.execute(
        "SELECT fingerprint, tokens, encrypted_response FROM response_cache "
        "WHERE model=? AND created_at>=? ORDER BY created_at DESC LIMIT ?",
        (model, cutoff, MAX_SCAN_ROWS),
    ).fetchall()
    for candidate in rows:
        stored = frozenset(candidate["tokens"].split())
        if len(stored) < MIN_TOKENS_FOR_FUZZY:
            continue
        score = _similarity(tokens, stored)
        if score >= SIMILARITY_THRESHOLD and (best is None or score > best[0]):
            best = (score, candidate)
    if best is None:
        return None
    db.execute("UPDATE response_cache SET hits=hits+1 WHERE fingerprint=?", (best[1]["fingerprint"],))
    return best[1]["encrypted_response"], "near"


def store(db: sqlite3.Connection, text: str, model: str, secret: bytes, encrypted_response: bytes) -> None:
    db.execute(
        "INSERT OR REPLACE INTO response_cache (fingerprint, tokens, model, encrypted_response, created_at, hits) "
        "VALUES (?, ?, ?, ?, ?, 0)",
        (
            fingerprint(text, model, secret),
            " ".join(sorted(hashed_tokens(text, secret))),
            model,
            encrypted_response,
            datetime.now(timezone.utc).isoformat(),
        ),
    )


def purge_expired(db: sqlite3.Connection) -> int:
    return db.execute("DELETE FROM response_cache WHERE created_at < ?", (_fresh_cutoff(),)).rowcount
