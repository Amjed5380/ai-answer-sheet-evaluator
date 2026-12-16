from pathlib import Path
from typing import Optional
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Root directory of the project
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Single source of truth: root .env
ROOT_ENV = BASE_DIR / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_ENV),
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # ---------------------------------------------------------
    # Phase 1: Gemini Extraction Configuration
    # ---------------------------------------------------------
    GEMINI_API_KEY: str = Field(default="")
    GEMINI_MODEL: str = Field(default="gemini-3.5-flash-lite")
    MAX_PDF_SIZE_MB: int = Field(default=50)
    GEMINI_MAX_RETRIES: int = Field(default=5)
    GEMINI_RETRY_BASE_DELAY: float = Field(default=2.0)
    REQUEST_DELAY_SECONDS: float = Field(default=0.0)
    LOG_LEVEL: str = Field(default="INFO")

    INLINE_BYTES_THRESHOLD_BYTES: int = Field(default=20 * 1024 * 1024)

    # ---------------------------------------------------------
    # Database Configuration (PostgreSQL)
    # ---------------------------------------------------------
    DATABASE_URL: str = Field(default="")

    # ---------------------------------------------------------
    # Storage & Vector DB Configuration
    # ---------------------------------------------------------
    STORAGE_DIR: Path = Field(default=BASE_DIR / "storage")
    CHROMA_DIR: Path = Field(default=BASE_DIR / "chroma_data")

    # ---------------------------------------------------------
    # OpenRouter API & Model Configuration
    # ---------------------------------------------------------
    OPENROUTER_API_KEY: str = Field(default="")
    OPENROUTER_BASE_URL: str = Field(default="https://openrouter.ai/api/v1")
    EMBEDDING_MODEL: str = Field(default="nvidia/nemotron-3.5-embed-1b:free")
    EMBEDDING_DIM: int = Field(default=2048)
    
    # Task prefixes for Nemotron embedding model (configurable, empty by default)
    EMBED_QUERY_PREFIX: str = Field(default="")
    EMBED_PASSAGE_PREFIX: str = Field(default="")

    # Evaluator and Chat LLM models (must be set in .env before calling evaluation)
    LLM_MODEL: str = Field(default="")
    LLM_FALLBACK_MODEL: str = Field(default="")
    LLM_FALLBACK_ENABLED: bool = Field(default=True)
    GEMINI_FALLBACK_ENABLED: bool = Field(default=True)
    GEMINI_FAST_EVAL_ENABLED: bool = Field(default=False)
    LLM_TIMEOUT_SECONDS: float = Field(default=45.0)
    LLM_CONNECT_TIMEOUT_SECONDS: float = Field(default=8.0)
    LLM_MAX_RETRIES: int = Field(default=2)
    CHAT_MODEL: str = Field(default="")

    # ---------------------------------------------------------
    # Security & Evaluation Thresholds
    # ---------------------------------------------------------
    JWT_SECRET: str = Field(default="demo-secret-key-change-in-production")
    JWT_ALGORITHM: str = Field(default="HS256")
    JWT_EXPIRE_MINUTES: int = Field(default=60 * 24 * 7)  # 7 days
    JWT_CLOCK_LEEWAY_SECONDS: int = Field(default=60)
    COPY_FLAG_THRESHOLD: float = Field(default=15.0)
    MIN_ANSWER_WORDS: int = Field(default=15)

    # ---------------------------------------------------------
    # Supabase Auth Verification
    # ---------------------------------------------------------
    SUPABASE_URL: str = Field(default="")
    VITE_SUPABASE_URL: str = Field(default="")
    SUPABASE_ANON_KEY: str = Field(default="")
    VITE_SUPABASE_ANON_KEY: str = Field(default="")
    SUPABASE_SERVICE_ROLE_KEY: str = Field(default="")
    SUPABASE_PDF_BUCKET: str = Field(default="answer-sheets")
    SUPABASE_JWT_SECRET: str = Field(default="")
    SUPABASE_JWT_AUDIENCE: str = Field(default="authenticated")

    @field_validator("STORAGE_DIR", "CHROMA_DIR", mode="after")
    @classmethod
    def anchor_relative_paths(cls, v: Path) -> Path:
        """Ensure relative paths in .env always resolve from project root BASE_DIR."""
        if not v.is_absolute():
            return (BASE_DIR / v).resolve()
        return v

    def ensure_dirs(self):
        """Ensure required runtime directories exist."""
        self.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        self.CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    def get_jwt_secret(self) -> str:
        secret = self.JWT_SECRET.strip().strip('"\'')
        if not secret:
            raise ValueError("JWT_SECRET is not configured in .env.")
        return secret

    def get_supabase_url(self) -> str:
        raw = self.SUPABASE_URL.strip() or self.VITE_SUPABASE_URL.strip()
        url = raw.strip('"\'').rstrip("/")
        if not url or "your-project-ref" in url:
            raise ValueError(
                "SUPABASE_URL is not configured in .env. "
                "Please set SUPABASE_URL to your Supabase project URL."
            )
        return url

    def get_supabase_storage_key(self) -> Optional[str]:
        for raw in (self.SUPABASE_SERVICE_ROLE_KEY, self.SUPABASE_ANON_KEY, self.VITE_SUPABASE_ANON_KEY):
            val = (raw or "").strip().strip('"\'')
            if val and "your_supabase_anon_key" not in val:
                return val
        return None

    def get_database_url(self) -> str:
        url = self.DATABASE_URL.strip().strip('"\'')
        if not url or "PASTE_YOUR_SUPABASE" in url:
            raise ValueError(
                "DATABASE_URL is not configured in .env. "
                "Please add your PostgreSQL connection string to .env."
            )
        if not url.startswith(("postgresql://", "postgresql+psycopg2://")):
            raise ValueError(
                "Invalid DATABASE_URL: only PostgreSQL URLs (postgresql:// or postgresql+psycopg2://) are supported."
            )
        return url

    def get_openrouter_api_key(self) -> str:
        key = self.OPENROUTER_API_KEY.strip().strip('"\'')
        if not key or key == "your_openrouter_api_key_here":
            raise ValueError(
                "OPENROUTER_API_KEY is not configured in .env. "
                "Please add your OpenRouter API key to the .env file."
            )
        return key

    def get_gemini_api_key(self) -> Optional[str]:
        key = self.GEMINI_API_KEY.strip().strip('"\'')
        if not key or key in ("your_gemini_api_key_here", "your-gemini-api-key"):
            return None
        return key

    def get_llm_model(self) -> str:
        model = self.LLM_MODEL.strip().strip('"\'')
        if not model:
            raise ValueError(
                "LLM_MODEL is not configured in .env. "
                "Please specify an evaluator model ID (e.g. nvidia/nemotron-3.5-lightning:free)."
            )
        return model

    def get_llm_fallback_model(self) -> Optional[str]:
        model = self.LLM_FALLBACK_MODEL.strip().strip('"\'')
        return model if model else None

    def get_chat_model(self) -> str:
        model = self.CHAT_MODEL.strip().strip('"\'')
        if not model:
            # Fallback to LLM_MODEL if CHAT_MODEL is not explicitly set
            if self.LLM_MODEL.strip().strip('"\'') != "":
                return self.get_llm_model()
            raise ValueError(
                "CHAT_MODEL is not configured in .env. "
                "Please specify a chat model ID in the .env file."
            )
        return model


settings = Settings()
settings.ensure_dirs()
