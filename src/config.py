from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path) -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(path)
        return
    except Exception:
        pass

    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class AppConfig:
    root: Path
    openai_api_key: str | None
    openai_model: str
    llm_backend: str

    @property
    def has_openai_key(self) -> bool:
        return bool(self.openai_api_key and self.openai_api_key.strip())


def get_config() -> AppConfig:
    _load_dotenv(PROJECT_ROOT / ".env")
    return AppConfig(
        root=PROJECT_ROOT,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        llm_backend=os.getenv("LLM_BACKEND", "openai").lower(),
    )


def require_openai_config() -> AppConfig:
    config = get_config()
    if not config.has_openai_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Create .env from .env.example.")
    return config
