import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


def _path_from_env(name: str, default: str) -> Path:
    path = Path(os.getenv(name, default))
    return path if path.is_absolute() else BASE_DIR / path

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", CHAT_MODEL)
JUDGE_REASONING_EFFORT = os.getenv("JUDGE_REASONING_EFFORT", "minimal")
CHAT_MODEL_MOCK_RANDOM = os.getenv("CHAT_MODEL_MOCK_RANDOM", "false").lower() in {
    "1",
    "true",
    "yes",
    "on",
}
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL")
MCP_SERVICE_NAME = os.getenv("MCP_SERVICE_NAME")

SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.90"))
SEMANTIC_TOP_K = int(os.getenv("SEMANTIC_TOP_K", "5"))
SEMANTIC_JUDGE_CONFIDENCE_THRESHOLD = float(
    os.getenv("SEMANTIC_JUDGE_CONFIDENCE_THRESHOLD", "0.80")
)

DB_PATH = os.getenv("DB_PATH", "cache.db")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_DIR = _path_from_env("LOG_DIR", "logs")
LOG_FILE = (
    _path_from_env("LOG_FILE", "")
    if os.getenv("LOG_FILE")
    else None
)

# Exact-ish matching. pyspellchecker is optional at import time, but is included
# in requirements.txt so production installs get dictionary-based correction.
SPELLCHECK_ENABLED = os.getenv("SPELLCHECK_ENABLED", "true").lower() in {
    "1",
    "true",
    "yes",
    "on",
}
SPELLCHECK_LANGUAGE = os.getenv("SPELLCHECK_LANGUAGE", "en")
SPELLCHECK_DISTANCE = int(os.getenv("SPELLCHECK_DISTANCE", "1"))
SPELLCHECK_MIN_WORD_LENGTH = int(os.getenv("SPELLCHECK_MIN_WORD_LENGTH", "4"))
SPELLCHECK_EXTRA_WORDS = {
    word.strip().lower()
    for word in os.getenv("SPELLCHECK_EXTRA_WORDS", "").split(",")
    if word.strip()
}

# Optional external capability router. It should accept POST JSON
# {"question": "..."} and return an MCP decision object.
MCP_CAPABILITY_CHECK_URL = os.getenv("MCP_CAPABILITY_CHECK_URL")
MCP_HTTP_TIMEOUT_SECONDS = float(os.getenv("MCP_HTTP_TIMEOUT_SECONDS", "5"))


def _load_mcp_catalog() -> list[dict[str, Any]]:
    raw = os.getenv("MCP_SERVICE_CATALOG_JSON", "[]")
    try:
        catalog = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("MCP_SERVICE_CATALOG_JSON must be valid JSON") from exc

    if not isinstance(catalog, list):
        raise ValueError("MCP_SERVICE_CATALOG_JSON must contain a JSON list")
    return catalog


MCP_SERVICE_CATALOG = _load_mcp_catalog()
