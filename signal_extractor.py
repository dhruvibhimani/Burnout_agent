"""
NLP-based signal extraction for the Burnout Agent.

Extracts structured wellness signals (sleep, workload, fatigue, mood)
from natural-language user messages using the LLM, with regex fallback.
"""

import re
import json
import os
from typing import Optional, Dict, Any

from langchain_mistralai import ChatMistralAI
from langchain_core.messages import SystemMessage, HumanMessage

from config import MISTRAL_API_KEY, MISTRAL_MODEL


# ---------------------------------------------------------------------------
# Extraction prompt loading
# ---------------------------------------------------------------------------

def load_extraction_prompt() -> str:
    path = os.path.join(os.path.dirname(__file__), "prompts", "extraction_system.txt")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

EXTRACTION_SYSTEM_PROMPT = load_extraction_prompt()


# ---------------------------------------------------------------------------
# Regex fallback patterns
# ---------------------------------------------------------------------------

SLEEP_PATTERNS = [
    (r"(?:slept|sleep|got)\s+(?:about\s+|around\s+|only\s+)?(\d+\.?\d*)\s*(?:hours?|hrs?|h\b)", None),
    (r"(\d+\.?\d*)\s*(?:hours?|hrs?)\s+(?:of\s+)?sleep", None),
    (r"(?:barely|didn\'?t|did not)\s+sleep", 3.0),
    (r"(?:couldn\'?t|could not)\s+sleep", 2.0),
    (r"(?:no|zero)\s+sleep", 1.0),
    (r"(?:slept|sleep)\s+(?:well|great|good)", 7.5),
    (r"(?:full|solid)\s+(?:night|rest)", 8.0),
]

WORKLOAD_KEYWORDS = {
    "overwhelmed": 9, "swamped": 9, "insane": 9, "crazy": 8,
    "hectic": 8, "busy": 7, "packed": 7, "loaded": 7,
    "moderate": 5, "normal": 5, "manageable": 4,
    "light": 3, "easy": 2, "relaxed": 2, "chill": 2, "free": 1,
}

FATIGUE_KEYWORDS = {
    "exhausted": 9, "drained": 9, "wiped": 9, "burnt out": 10,
    "burned out": 10, "dead tired": 9, "so tired": 8,
    "tired": 7, "fatigued": 7, "worn out": 8, "sleepy": 6,
    "low energy": 6, "okay": 4, "fine": 4,
    "energized": 2, "refreshed": 2, "great": 2, "amazing": 1,
}

MOOD_KEYWORDS = {
    "stressed": "stressed", "anxious": "anxious", "worried": "worried",
    "frustrated": "frustrated", "angry": "angry", "upset": "upset",
    "sad": "sad", "depressed": "depressed", "down": "down",
    "happy": "happy", "good": "positive", "great": "positive",
    "excited": "excited", "hopeful": "hopeful", "calm": "calm",
    "neutral": "neutral", "meh": "indifferent", "fine": "neutral",
}


# ---------------------------------------------------------------------------
# Extractor class
# ---------------------------------------------------------------------------

class SignalExtractor:
    """Extracts wellness signals from user messages."""

    def __init__(self):
        self.llm = ChatMistralAI(
            model=MISTRAL_MODEL,
            api_key=MISTRAL_API_KEY,
            temperature=0,
            max_tokens=256,
        )

    def extract(self, message: str) -> dict:
        """
        Extract wellness signals from *message*.
        Returns dict with keys: sleep_hours, workload_level, fatigue_level, mood.
        """
        try:
            result = self._llm_extract(message)
            if result and any(v is not None for v in result.values()):
                return result
        except Exception:
            pass

        # Fallback to regex
        return self._regex_extract(message)

    # -- LLM extraction ------------------------------------------------------

    def _llm_extract(self, message: str) -> Optional[dict]:
        response = self.llm.invoke([
            SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
            HumanMessage(content=message),
        ])
        text = response.content.strip()

        # Try to find JSON in the response
        json_match = re.search(r"\{[^}]+\}", text, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())
            return self._validate(data)
        return None

    # -- Regex fallback ------------------------------------------------------

    def _regex_extract(self, message: str) -> dict:
        msg_lower = message.lower()
        return {
            "sleep_hours": self._extract_sleep(msg_lower),
            "workload_level": self._extract_keyword_level(msg_lower, WORKLOAD_KEYWORDS),
            "fatigue_level": self._extract_keyword_level(msg_lower, FATIGUE_KEYWORDS),
            "mood": self._extract_mood(msg_lower),
        }

    @staticmethod
    def _extract_sleep(text: str) -> Optional[float]:
        for pattern, fixed_val in SLEEP_PATTERNS:
            m = re.search(pattern, text, re.IGNORECASE)
            if m:
                if fixed_val is not None:
                    return fixed_val
                return float(m.group(1))
        return None

    @staticmethod
    def _extract_keyword_level(text: str, keyword_map: dict) -> Optional[int]:
        for keyword, level in keyword_map.items():
            if keyword in text:
                return level
        return None

    @staticmethod
    def _extract_mood(text: str) -> Optional[str]:
        for keyword, mood in MOOD_KEYWORDS.items():
            if keyword in text:
                return mood
        return None

    # -- validation ----------------------------------------------------------

    @staticmethod
    def _validate(data: dict) -> dict:
        result: Dict[str, Any] = {
            "sleep_hours": None,
            "workload_level": None,
            "fatigue_level": None,
            "mood": None,
        }
        if data.get("sleep_hours") is not None:
            try:
                val = float(data["sleep_hours"])
                result["sleep_hours"] = max(0, min(val, 24))
            except (ValueError, TypeError):
                pass

        if data.get("workload_level") is not None:
            try:
                val = int(data["workload_level"])
                result["workload_level"] = max(1, min(val, 10))
            except (ValueError, TypeError):
                pass

        if data.get("fatigue_level") is not None:
            try:
                val = int(data["fatigue_level"])
                result["fatigue_level"] = max(1, min(val, 10))
            except (ValueError, TypeError):
                pass

        if data.get("mood") and isinstance(data["mood"], str):
            result["mood"] = data["mood"].strip().lower()

        return result
