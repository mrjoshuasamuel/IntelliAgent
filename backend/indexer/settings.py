import json
import logging
import os
from pathlib import Path
from threading import Lock

logger = logging.getLogger(__name__)

SETTINGS_PATH = Path("./settings.json")

# ---------------------------------------------------------------
# Environment variables (.env) take priority over settings.json.
# Create a .env file in backend/ with any of these keys:
#
#   LLM_PROVIDER=gemini          # gemini | claude | ollama
#   GEMINI_API_KEY=AIza...
#   GEMINI_MODEL=gemini-2.0-flash
#   CLAUDE_API_KEY=sk-ant-...
#   CLAUDE_MODEL=claude-sonnet-4-20250514
#   OLLAMA_URL=http://localhost:11434
#   OLLAMA_MODEL=llama3.2
#
# Values set via the Settings UI are saved to settings.json.
# .env values always override settings.json on startup.
# ---------------------------------------------------------------

_DEFAULT_SETTINGS = {
    "llm_provider": "gemini",
    "gemini_api_key": "",
    "gemini_model": "gemini-2.0-flash",
    "claude_api_key": "",
    "claude_model": "claude-sonnet-4-20250514",
    "ollama_url": "http://localhost:11434",
    "ollama_model": "llama3.2",
}

# Maps settings key -> env var name
_ENV_MAP = {
    "llm_provider": "LLM_PROVIDER",
    "gemini_api_key": "GEMINI_API_KEY",
    "gemini_model": "GEMINI_MODEL",
    "claude_api_key": "CLAUDE_API_KEY",
    "claude_model": "CLAUDE_MODEL",
    "ollama_url": "OLLAMA_URL",
    "ollama_model": "OLLAMA_MODEL",
}

_lock = Lock()
_settings: dict | None = None


def _load() -> dict:
    global _settings
    if _settings is not None:
        return _settings

    # Start with defaults
    merged = {**_DEFAULT_SETTINGS}

    # Layer 1: settings.json (UI-saved values)
    if SETTINGS_PATH.exists():
        try:
            raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            merged.update(raw)
        except Exception:
            logger.exception("Failed to load settings.json, using defaults")

    # Layer 2: env vars override everything (from .env or system)
    for key, env_var in _ENV_MAP.items():
        env_val = os.environ.get(env_var)
        if env_val:
            merged[key] = env_val

    _settings = merged
    return _settings


def get_settings() -> dict:
    with _lock:
        return {**_load()}


def update_settings(updates: dict) -> dict:
    with _lock:
        current = _load()
        for key, value in updates.items():
            if key in _DEFAULT_SETTINGS:
                current[key] = value

        global _settings
        _settings = current

        SETTINGS_PATH.write_text(
            json.dumps(_settings, indent=2),
            encoding="utf-8",
        )
        return {**_settings}
