"""All settings come from environment variables / .env (see .env.example)."""
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # chat
    ollama_base_url: str = "http://127.0.0.1:11434"
    chat_model: str = "deepseek-r1:1.5b"
    chat_reasoning: bool = False
    chat_temperature: float = 0.2
    chat_max_tokens: int = 1024
    chat_num_ctx: int = 4096
    request_timeout: float = 180.0
    history_turns: int = 8

    # embeddings / rag
    embedding_backend: str = "sentence-transformers"  # or "hashing" (tests only, not semantic)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    retrieval_top_k: int = 4
    retrieval_min_score: float = 0.25
    chunk_size: int = 800
    chunk_overlap: int = 120
    max_upload_mb: int = 10
    max_pdf_pages: int = 300

    # image
    comfyui_url: str = "http://127.0.0.1:8188"
    image_workflow_t2i: str = "workflows/qwen_image_t2i_api.json"
    image_workflow_edit: str = "workflows/qwen_image_edit_api.json"
    image_timeout: float = 900.0

    # video
    minimax_local_enabled: bool = False
    minimax_api_key: str = ""
    minimax_allow_paid_calls: bool = False
    minimax_api_base_url: str = ""
    minimax_submit_path: str = ""
    minimax_query_path: str = ""
    minimax_price_per_second_usd: float = 0.13

    deepagent_backend: str = "workspace"
    log_level: str = "INFO"
    data_dir: Path = ROOT / "data"
    backend_url: str = "http://127.0.0.1:8000"

    @field_validator("chat_model")
    @classmethod
    def _no_cloud_models(cls, v: str) -> str:
        # Ollama ":cloud" tags run on Ollama's servers and are billed. Never allow them silently.
        if v.strip().lower().endswith("cloud"):
            raise ValueError("Cloud-routed Ollama tags are blocked: this app is local-only.")
        return v.strip()

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_ok(cls, v: int, info):
        if v < 0 or v >= info.data.get("chunk_size", 800):
            raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE")
        return v

    # derived paths
    @property
    def runtime_dir(self) -> Path:
        return self.data_dir / "runtime"

    @property
    def db_path(self) -> Path:
        return self.runtime_dir / "app.db"

    @property
    def workspace_dir(self) -> Path:
        return self.runtime_dir / "agent_workspace"

    @property
    def image_dir(self) -> Path:
        return self.runtime_dir / "images"

    @property
    def video_dir(self) -> Path:
        return self.runtime_dir / "videos"

    @property
    def boq_csv(self) -> Path:
        return self.data_dir / "sample_boq.csv"

    def ensure_dirs(self) -> None:
        for p in (self.runtime_dir, self.workspace_dir, self.image_dir, self.video_dir):
            p.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s
