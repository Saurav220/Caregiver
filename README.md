# Careline local sync demo

This app now has a working FastAPI service. It saves pending requests in an encrypted SQLite database, retries them every 12 seconds, and can send them to an OpenAI-compatible Chat Completions endpoint.

## Run it

1. Create a `.env` file from `.env.example` and provide all three cloud settings. The key stays only on the server; it is never sent to the browser.
2. Install dependencies: `python -m pip install -r requirements.txt`
3. In PowerShell, load the environment variables for the current session, for example:

   ```powershell
   $env:CLOUD_LLM_URL = 'https://your-provider.example/v1/chat/completions'
   $env:CLOUD_LLM_API_KEY = 'your-key'
   $env:CLOUD_LLM_MODEL = 'your-model'
   python -m uvicorn server:app --reload --port 8000
   ```

4. Open `http://127.0.0.1:8000`.

When a cloud endpoint is unavailable or unconfigured, commands remain pending and the server automatically retries after the connection returns.

## Safety layer

`safety.py` classifies every message *before* it reaches the queue or the cloud. Anything it flags is answered on the device, is never sent to the provider, and is never added to the retry queue — so a crisis message cannot sit waiting for a network.

| Category | Handling |
| --- | --- |
| `crisis` | Self-harm or suicidal content. Answers with crisis lines and emergency numbers. |
| `emergency` | Time-critical symptoms. Directs to emergency care. |
| `medical_advice` | Dosage, diagnosis, interactions. Redirects to a pharmacist or prescriber, keeps the question on-device to raise at an appointment. |
| `sexual` | Declines, and offers the clinical path if it was actually a health question. |

The classifier is local regex rather than a model, so it works offline, adds no latency, and cannot be talked around by the message it is screening. The trade-off is recall on paraphrase; the hardened system prompt in `server.py` is the second layer. Clinical wording ("rash", "catheter", "urinary infection") is explicitly exempted from the sexual-content rules so ordinary care talk is not refused.

Region defaults follow the app's `en-IN` speech default and are overridable:

```powershell
$env:CARELINE_EMERGENCY_NUMBER = '999'
$env:CARELINE_CRISIS_LINE = 'Samaritans 116 123'
```

## Response cache

`cache.py` catches repeat and near-duplicate questions before they cost an API call. Matching is lexical — normalise, stem, drop filler, then cosine over token sets — not embedding-based, so it stays offline-capable and free. It catches reordering, filler, contractions, and plurals; it does not catch true paraphrase. `cache._similarity` is the seam to swap in embeddings.

Two guards matter more than hit rate: only first-turn questions are cached (a follow-up means nothing without its history), and time-relative questions are never cached ("has she taken it yet"). Entries expire after 24 hours. The cache index stores keyed HMAC digests, not plaintext, so it does not put a searchable bag of words next to an otherwise-encrypted database.

## Retry policy

Previously a permanently broken action retried on the 12-second loop forever — 7,200 failed calls a day. Now:

- Exponential backoff from 12s, capped at 1 hour, giving up after 8 attempts.
- **Holds** (offline, or no cloud configured) do not count against the attempt budget, so a long outage cannot bury the queue in `failed`. This preserves the offline-first behaviour above.
- **Permanent errors** (400, 401, 403, 404, 405, 413, 422) fail immediately — retrying a wrong API key or model name never succeeds.
- Exhausted actions move to `failed`, leave the retry loop, and surface in the UI under "Needs your attention" with a manual retry that resets the budget.

`GET /api/health` reports `failedCount` and cache entry/hit counts.

## Tests

```bash
python test_safety.py
```

A golden set of 41 safety cases, 7 cache-matching cases, and guards for precedence, cache isolation, and backoff bounds. The negative cases carry the weight: a care app that refuses "log that mum took her 10mg tablet" is broken, and that failure ships unnoticed far more easily than a missed refusal.
