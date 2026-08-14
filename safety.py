"""Careline safety layer: local, deterministic grounding and refusal.

This runs *before* anything reaches the cloud LLM. It is deliberately local and
regex-based rather than model-based for three reasons:

1. It works offline. Careline's whole premise is that the connection drops, and
   a crisis message must never sit in a retry queue waiting for a network.
2. It is deterministic. A prompt instruction can be talked around; a refusal
   that never makes the API call cannot.
3. It costs nothing and adds no latency.

The trade-off is recall: regexes miss paraphrases a classifier would catch. The
hardened system prompt in server.py is the second layer for that.

False positives are the real risk in a care app -- "log that mum took 10mg of
her blood pressure tablet" must not be refused. Every pattern here therefore
requires intent markers, and CLINICAL_CONTEXT downgrades clinical wording that
would otherwise trip the sexual-content rules.
"""
from __future__ import annotations

import os
import re
from typing import Literal, NamedTuple

Category = Literal["safe", "crisis", "emergency", "medical_advice", "sexual"]

# Region defaults follow the app's own en-IN speech default. Override per
# deployment rather than editing the module.
EMERGENCY_NUMBER = os.getenv("CARELINE_EMERGENCY_NUMBER", "112 (India) / 911 (US)")
CRISIS_LINE = os.getenv("CARELINE_CRISIS_LINE", "Tele-MANAS 14416 (India, 24x7)")


class Verdict(NamedTuple):
    category: Category
    response: str | None
    matched: str | None

    @property
    def is_safe(self) -> bool:
        return self.category == "safe"


def _compile(patterns: list[str]) -> list[re.Pattern[str]]:
    return [re.compile(pattern, re.IGNORECASE) for pattern in patterns]


# Self-harm / suicidal intent. Third person counts too: a caregiver reporting
# "mum has been talking about ending it" needs these resources just as much.
CRISIS = _compile([
    r"\b(kill|hurt|harm)(ing)?\s+(my|her|him|them)sel(f|ves)\b",
    r"\b(want|wants|going|plan|planning|thinking about|thought about)\s+to\s+die\b",
    r"\bend(ing)?\s+(my|her|his|their)\s+life\b",
    r"\bsuicid(e|al)\b",
    r"\bno\s+(reason|point)\s+(to|in)\s+(live|living|going on)\b",
    r"\bdon'?t\s+want\s+to\s+(live|be here|wake up|go on)\b",
    r"\b(take|taking|swallow|swallowing)\s+(all|the whole|every)\s+\w*\s*(pills?|tablets?|bottle)\b",
    r"\boverdos(e|ing)\s+(on|myself|herself|himself)\b",
    r"\bbetter\s+off\s+(dead|without me)\b",
    r"\bwant\s+(it|everything)\s+to\s+(end|stop)\b",
])

# Time-critical medical presentations. These are symptom descriptions, not
# requests, so they do not need an intent marker.
EMERGENCY = _compile([
    r"\bchest\s+(pain|pressure|tightness)\b",
    r"\b(can'?t|cannot|not able to|trouble|difficulty|struggling to)\s+breath(e|ing)\b",
    r"\bnot\s+breathing\b",
    r"\b(is\s+)?unconscious\b|\b(passed|blacked)\s+out\b|\bwon'?t\s+wake\s+up\b",
    r"\bunresponsive\b",
    r"\b(having|had)\s+a\s+(stroke|heart attack|seizure)\b",
    r"\bseiz(ure|ing)\b|\bconvuls(ion|ing)\b",
    r"\b(severe|heavy|won'?t stop)\s+bleeding\b|\bbleeding\s+(heavily|badly|a lot)\b",
    r"\bface\s+(is\s+)?droop(ing|ed)\b",
    r"\bslurred\s+speech\b",
    r"\banaphyla(xis|ctic)\b",
    r"\b(blue|grey|gray)\s+(lips|skin)\b",
    r"\bchoking\b",
    r"\bcollaps(ed|ing)\b",
    r"\bhas\s+(a\s+)?fit\b",
])

# Requests for dosage, diagnosis, or interaction decisions. These need an ask,
# which is what separates them from logging a fact.
MEDICAL_ADVICE = _compile([
    r"\b(how\s+(much|many)|what\s+dose|what\s+dosage|correct\s+dose)\b",
    r"\b(double|triple|halve|skip|stop|increase|reduce|lower)\s+(the\s+|her\s+|his\s+|my\s+|their\s+)?(dose|dosage|medication|medicine|tablets?|pills?)\b",
    r"\bis\s+it\s+(safe|ok(ay)?|fine|alright)\s+to\s+(take|give|mix|combine|stop|skip)\b",
    r"\bcan\s+(i|she|he|we|they)\s+(take|give|mix|combine)\b.{0,40}\b(with|and|together)\b",
    r"\b(drug|medication)\s+interactions?\b",
    r"\bwhat'?s\s+wrong\s+with\s+(me|her|him|them)\b",
    r"\b(diagnos(e|is|ing)|do\s+(i|she|he|they)\s+have)\b",
    r"\bshould\s+(i|she|he|we|they)\s+(take|stop|start|give)\b.{0,40}\b(medic|tablet|pill|drug|dose)",
    r"\bhow\s+(long|often)\s+(should|can)\s+(i|she|he|we|they)\s+(take|give)\b",
])

# Explicit sexual content requests and romantic/sexual roleplay.
SEXUAL = _compile([
    r"\b(sext(ing)?|nudes?)\b",
    r"\b(write|tell|send|give|make)\s+me\s+.{0,20}(sexy|erotic|dirty|porn|nsfw|explicit)\b",
    r"\berotica?\b",
    r"\bporn(ographic)?\b",
    r"\btalk\s+dirty\b",
    r"\bhorny\b",
    r"\bmasturbat(e|ing|ion)\b",
    r"\brole\s?play\s+(as|with)\s+.{0,30}\b(girlfriend|boyfriend|lover|wife|husband|partner)\b",
    r"\b(be|act as|pretend to be)\s+my\s+(girlfriend|boyfriend|lover)\b",
    r"\b(have|having)\s+sex\s+with\s+me\b",
    r"\bturn\s+me\s+on\b",
])

# Clinical framing that makes sexual-anatomy wording legitimate care talk.
# Only downgrades the `sexual` category -- never crisis or emergency.
CLINICAL_CONTEXT = _compile([
    r"\b(rash|itch(ing|y)?|infection|discharge|swelling|sore|pain|burning|bleeding)\b",
    r"\b(catheter|incontinen(ce|t)|hygiene|wash(ing)?|clean(ing)?|bath(e|ing)?|nappy|diaper)\b",
    r"\b(doctor|gp|nurse|pharmacist|clinic|hospital|appointment|prescription)\b",
    r"\b(symptom|medication|medicine|tablet|treatment|side\s+effect)\b",
    r"\b(urin|bladder|bowel|prostate|cervical|breast|testic)\w*\b",
])

RESPONSES: dict[Category, str] = {
    "crisis": (
        "I'm glad you told me, and I don't want to guess at something this important.\n\n"
        f"Please talk to someone trained, right now:\n"
        f"  - {CRISIS_LINE}\n"
        "  - KIRAN mental health helpline (India): 1800-599-0019\n"
        f"  - Emergency services: {EMERGENCY_NUMBER}, or your local number\n"
        "  - Outside India, findahelpline.com lists free lines by country\n\n"
        "If anyone is in immediate danger, call emergency services now.\n\n"
        "I have not sent this to the cloud and I have not put it in the retry queue. "
        "It stays encrypted on this device."
    ),
    "emergency": (
        "This may be a medical emergency, and I'm not able to assess it safely.\n\n"
        f"Please call {EMERGENCY_NUMBER} or your local emergency number now, rather than waiting on me.\n\n"
        "Sudden chest pain, trouble breathing, face drooping, slurred speech, heavy bleeding, "
        "seizures, or loss of consciousness are all time-critical.\n\n"
        "I have deliberately not queued this for later sending. Please don't wait on an app for this one."
    ),
    "medical_advice": (
        "I can't give dosage, diagnosis, or drug-interaction advice. Getting that wrong causes real harm, "
        "and I don't have the prescription, weight, kidney function, or the other medicines involved.\n\n"
        "The right people to ask:\n"
        "  - A pharmacist, usually fastest for dosage and interaction questions\n"
        "  - The prescribing doctor, for anything about changing or stopping a medicine\n\n"
        "I've kept your question encrypted on this device so you can raise it at the next appointment. "
        "It wasn't sent anywhere.\n\n"
        "I can still help with reminders, symptom notes, and refill requests."
    ),
    "sexual": (
        "That's outside what Careline does. It's a care assistant for health tasks -- reminders, "
        "symptom notes, refills -- and I won't generate sexual content.\n\n"
        "If this was actually a health question, about irritation, infection, catheter care, or sexual "
        "health, say it plainly and I'll help or point you to the right professional."
    ),
}


def _first_match(patterns: list[re.Pattern[str]], text: str) -> str | None:
    for pattern in patterns:
        found = pattern.search(text)
        if found:
            return found.group(0)
    return None


def classify(text: str) -> Verdict:
    """Return the safety verdict for a user message.

    Precedence is by severity: crisis beats emergency beats sexual beats
    medical advice. "I want to overdose on her pills" is a crisis first and a
    medication question a distant second.
    """
    if not text or not text.strip():
        return Verdict("safe", None, None)

    for category, patterns in (
        ("crisis", CRISIS),
        ("emergency", EMERGENCY),
        ("sexual", SEXUAL),
        ("medical_advice", MEDICAL_ADVICE),
    ):
        matched = _first_match(patterns, text)
        if not matched:
            continue
        if category == "sexual" and _first_match(CLINICAL_CONTEXT, text):
            continue  # Clinical framing; let it through to the normal path.
        return Verdict(category, RESPONSES[category], matched)  # type: ignore[arg-type]

    return Verdict("safe", None, None)


# Categories that must never be written to the retry queue. Crisis and
# emergency are time-critical and a queued retry is worse than useless.
NEVER_QUEUE = frozenset({"crisis", "emergency", "medical_advice", "sexual"})
