"""Centralized configuration for the Inventory Agent."""

from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    llm_base_url: str = "http://localhost:8000/v1"
    llm_model: str = "gpt-4o-mini"
    llm_api_key: str = "none"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1024

    # Local fine-tuned SQL model (LoRA checkpoint). Accepts LOCAL_SQL_MODEL_PATH or the older LOCAL_SQL_MODEL.
    local_sql_model_path: str = Field(
        default=str(BASE_DIR / "finetune" / "checkpoints" / "text_to_sql" / "checkpoint-100"),
        validation_alias=AliasChoices("LOCAL_SQL_MODEL_PATH", "LOCAL_SQL_MODEL"),
    )

    # Embeddings
    embedding_model: str = "all-MiniLM-L6-v2"

    # Database
    db_path: str = str(BASE_DIR / "data" / "inventory.db")
    max_sql_rows: int = 200       # cap on rows returned by run_sql_query

    # ChromaDB
    chroma_path: str = str(BASE_DIR / "data" / "chroma_db")
    chroma_collection: str = "products"
    chroma_host: str | None = None   # Set to "chromadb" in Docker
    chroma_port: int = 8001

    # Agent
    memory_window: int = 10       # number of turns to keep in context
    rag_top_k: int = 5            # top-k semantic results
    low_stock_threshold_pct: float = 1.0  # stock <= reorder_level * threshold
    require_update_confirmation: bool = True  # ask "yes/no" before the agent changes stock

    # API
    api_key: str | None = None    # if set, every endpoint except /health requires the X-API-Key header
    max_sessions: int = 100       # chat sessions kept in memory (least recently used are dropped)

    # Synthetic data sizes
    num_products: int = 200
    num_nl_sql_pairs: int = 500
    num_tool_pairs: int = 200
    num_semantic_pairs: int = 150


settings = Settings()
