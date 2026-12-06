from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- LLM & Embeddings ---
    groq_api_key: str
    jina_api_key: str
    cohere_api_key: str = ""
    gemini_api_key: str | None = None
    openai_api_key: str | None = None
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "legal_docs"
    embed_model: str = "embed-english-v3.0"
    llm_model: str = "llama-3.1-8b-instant"
    similarity_top_k: int = 5
    upload_dir: str = "./uploads"
    max_upload_mb: int = 50

    # --- Google OAuth 2.0 ---
    google_client_id: str
    google_client_secret: str
    google_redirect_uri: str = "http://localhost:8000/auth/google/callback"

    # --- Session signing ---
    # Generate with: python -c "import secrets; print(secrets.token_hex(32))"
    session_secret_key: str
    session_max_age: int = 604800  # 7 days in seconds

    # --- Apify ---
    apify_api_token: str

    # --- SMTP (Email) ---
    # Use a Gmail address + a Gmail App Password (not your login password).
    # App Password: https://myaccount.google.com/apppasswords
    smtp_email: str = ""
    smtp_password: str = ""
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587


settings = Settings()
