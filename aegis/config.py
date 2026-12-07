import os
from pathlib import Path
from typing import Any


# Determine project root (aegis package parent directory)
_PROJECT_ROOT = Path(__file__).parent.parent


class Config:
    SECRET_KEY: str = (
        os.environ.get("SECRET_KEY") or "aegis-secret-key-change-in-production"
    )
    UPLOAD_FOLDER: str = os.path.join(os.getcwd(), "uploads")
    MAX_CONTENT_LENGTH_IN_BYTES: int = 16 * 1024 * 1024
    # Flask only enforces the key named MAX_CONTENT_LENGTH; the *_IN_BYTES name
    # above was never applied, so the upload cap was silently doing nothing.
    MAX_CONTENT_LENGTH: int = MAX_CONTENT_LENGTH_IN_BYTES
    ALLOWED_EXTENSIONS: set[str] = {"zip"}

    OLLAMA_BASE_URL: str = os.environ.get("OLLAMA_BASE_URL") or "http://localhost:11434"
    OLLAMA_MODEL: str = os.environ.get("OLLAMA_MODEL") or "gpt-oss:120b-cloud"

    # HuggingFace models cache directory (under project root)
    MODELS_CACHE_DIR: str = os.environ.get("AEGIS_MODELS_CACHE") or str(
        _PROJECT_ROOT / "models_cache"
    )

    # --- External symbolic-analysis binaries (Semgrep/Joern/CodeQL) ----------
    # Paths default to the binary name on PATH. Each detector is additionally
    # gated by its own AEGIS_ENABLE_<DETECTOR> flag (see aegis/detectors/flags.py).
    SEMGREP_PATH: str = os.environ.get("AEGIS_SEMGREP_PATH") or "semgrep"
    JOERN_PATH: str = os.environ.get("AEGIS_JOERN_PATH") or "joern"
    CODEQL_PATH: str = os.environ.get("AEGIS_CODEQL_PATH") or "codeql"

    @staticmethod
    def init_app(app: Any) -> None:
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
        # Ensure models cache directory exists
        os.makedirs(Config.MODELS_CACHE_DIR, exist_ok=True)
