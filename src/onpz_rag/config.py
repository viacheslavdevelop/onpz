"""Centralized application configuration loaded from YAML and environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

DEFAULT_CONFIG_REL = Path("configs/settings.yaml")


def find_project_root(start: Path | None = None) -> Path:
    """Locate repository root by searching upwards for pyproject.toml."""
    env_root = os.getenv("ONPZ_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    origin = (start or Path(__file__)).resolve()
    for candidate in (origin, *origin.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd().resolve()


class PathsConfig(BaseModel):
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    index_dir: str = "data/index"
    eval_dataset: str = "eval/dataset.json"
    eval_runs_dir: str = "eval/runs"
    glossary_path: str = "configs/glossary.yaml"


class IngestionConfig(BaseModel):
    max_tokens: int = Field(default=220, ge=32)
    list_min_items: int = Field(default=3, ge=2)
    tokens_per_word: float = Field(default=1.3, gt=0.0)
    normalize_math: bool = True


class RetrievalConfig(BaseModel):
    embedding_model: str = "sergeyzh/rubert-tiny-turbo"
    local_files_only: bool = False
    default_method: str = "hybrid"
    default_top_k: int = Field(default=5, ge=1)
    default_alpha: float = Field(default=0.7, ge=0.0, le=1.0)
    candidate_pool_size: int = Field(default=20, ge=1)


class LLMConfig(BaseModel):
    base_url: str = "http://127.0.0.1:8080/v1"
    model: str = "t-lite-it-2.1"
    timeout_s: float = Field(default=180.0, gt=0.0)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    top_k: int = Field(default=20, ge=1)
    repeat_penalty: float = Field(default=1.05, ge=0.0)
    seed: int = 42
    max_context_chars: int = Field(default=9000, ge=500)
    retry_count: int = Field(default=2, ge=0)
    retry_delay_s: float = Field(default=2.0, ge=0.0)


class ServerConfig(BaseModel):
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    ui_host: str = "127.0.0.1"
    ui_port: int = Field(default=7860, ge=1, le=65535)


class Settings(BaseModel):
    root_dir: Path = Field(default_factory=find_project_root)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)

    def resolve_path(self, raw: str | Path) -> Path:
        path = Path(raw).expanduser()
        return path if path.is_absolute() else (self.root_dir / path).resolve()

    @property
    def raw_dir(self) -> Path:
        return self.resolve_path(self.paths.raw_dir)

    @property
    def processed_dir(self) -> Path:
        return self.resolve_path(self.paths.processed_dir)

    @property
    def index_dir(self) -> Path:
        return self.resolve_path(self.paths.index_dir)

    @property
    def chunks_path(self) -> Path:
        return self.index_dir / "chunks.jsonl"

    @property
    def bm25_tokens_path(self) -> Path:
        return self.index_dir / "bm25_tokens.json"

    @property
    def faiss_index_path(self) -> Path:
        return self.index_dir / "faiss_index.bin"

    @property
    def faiss_ids_path(self) -> Path:
        return self.index_dir / "faiss_chunk_ids.json"

    @property
    def eval_dataset_path(self) -> Path:
        return self.resolve_path(self.paths.eval_dataset)

    @property
    def eval_runs_dir(self) -> Path:
        return self.resolve_path(self.paths.eval_runs_dir)

    @property
    def glossary_path(self) -> Path:
        return self.resolve_path(self.paths.glossary_path)


def _apply_env_overrides(data: dict[str, Any]) -> dict[str, Any]:
    paths = dict(data.get("paths") or {})
    retrieval = dict(data.get("retrieval") or {})
    llm = dict(data.get("llm") or {})

    if os.getenv("ONPZ_PROCESSED_DIR"):
        paths["processed_dir"] = os.environ["ONPZ_PROCESSED_DIR"]
    if os.getenv("ONPZ_INDEX_DIR"):
        paths["index_dir"] = os.environ["ONPZ_INDEX_DIR"]

    if os.getenv("ONPZ_EMBEDDING_MODEL"):
        retrieval["embedding_model"] = os.environ["ONPZ_EMBEDDING_MODEL"]
    if os.getenv("ONPZ_LOCAL_FILES_ONLY", "").lower() in {"1", "true", "yes"} or (
        os.getenv("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes"}
    ):
        retrieval["local_files_only"] = True

    if os.getenv("LLM_BASE_URL"):
        llm["base_url"] = os.environ["LLM_BASE_URL"]
    if os.getenv("LLM_MODEL"):
        llm["model"] = os.environ["LLM_MODEL"]
    if os.getenv("LLM_TIMEOUT"):
        llm["timeout_s"] = float(os.environ["LLM_TIMEOUT"])

    return {**data, "paths": paths, "retrieval": retrieval, "llm": llm}


def load_settings(
    config_path: Path | str | None = None,
    *,
    root_dir: Path | None = None,
) -> Settings:
    """Load settings from YAML file and apply environment variable overrides."""
    root = (root_dir or find_project_root()).resolve()
    resolved_config = (
        Path(config_path)
        if config_path is not None
        else Path(os.getenv("ONPZ_CONFIG") or (root / DEFAULT_CONFIG_REL))
    )

    raw_data: dict[str, Any] = {}
    if resolved_config.is_file():
        loaded = yaml.safe_load(resolved_config.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw_data = loaded

    raw_data = _apply_env_overrides(raw_data)
    raw_data["root_dir"] = root
    return Settings.model_validate(raw_data)
