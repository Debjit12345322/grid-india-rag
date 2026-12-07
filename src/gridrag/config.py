from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_CONFIG = Path("config.toml")


@dataclass
class Settings:
    raw: dict[str, Any] = field(default_factory=dict)
    root: Path = Path(".")

    def get(self, section: str, key: str, default: Any = None) -> Any:
        return self.raw.get(section, {}).get(key, default)

    def _path(self, value: str | Path) -> Path:
        p = Path(value).expanduser()
        return p if p.is_absolute() else (self.root / p)

    # --- locations -------------------------------------------------------------------
    @property
    def database_url(self) -> str:
        return os.environ.get("DATABASE_URL") or self.get("database", "url", "postgresql://psp:psp@localhost:5432/psp")

    @property
    def pipeline_root(self) -> Path:
        return self._path(os.environ.get("GRIDRAG_PIPELINE_ROOT") or self.get("pipeline", "root", "../grid-india-pipeline"))

    @property
    def cache_dir(self) -> Path:
        return self._path(self.get("paths", "cache_dir", "cache"))

    @property
    def index_dir(self) -> Path:
        return self._path(self.get("paths", "index_dir", "indexes"))

    @property
    def data_dir(self) -> Path:
        return self._path(self.get("paths", "data_dir", "data"))

    @property
    def runs_dir(self) -> Path:
        return self._path(self.get("paths", "runs_dir", "runs"))

    @property
    def results_dir(self) -> Path:
        return self._path(self.get("paths", "results_dir", "results"))

    # --- models ----------------------------------------------------------------------
    @property
    def embed_backend(self) -> str:
        return os.environ.get("EMBED_BACKEND") or self.get("embedding", "backend", "sentence-transformers")

    @property
    def embed_model(self) -> str:
        return os.environ.get("EMBED_MODEL") or self.get("embedding", "model", "BAAI/bge-small-en-v1.5")

    @property
    def embed_device(self) -> str:
        return os.environ.get("EMBED_DEVICE") or self.get("embedding", "device", "auto")

    @property
    def rerank_model(self) -> str:
        return os.environ.get("RERANK_MODEL") or self.get("reranker", "model", "cross-encoder/ms-marco-MiniLM-L-6-v2")

    @property
    def llm_base_url(self) -> str:
        return os.environ.get("LLM_BASE_URL") or self.get("llm", "base_url", "http://localhost:11434/v1")

    @property
    def llm_model(self) -> str:
        return os.environ.get("LLM_MODEL") or self.get("llm", "model", "qwen2.5:7b")

    @property
    def llm_api_key(self) -> str:
        return os.environ.get("LLM_API_KEY") or "not-needed"


def load_settings(path: str | Path | None = None) -> Settings:
    p = Path(path) if path else DEFAULT_CONFIG
    if not p.exists():
        return Settings({}, Path("."))
    with open(p, "rb") as f:
        return Settings(tomllib.load(f), p.resolve().parent)
