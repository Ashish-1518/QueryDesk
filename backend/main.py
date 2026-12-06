from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from llama_index.core import Settings as LISettings, StorageContext, VectorStoreIndex
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.groq import Groq
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PayloadSchemaType, VectorParams
from starlette.middleware.sessions import SessionMiddleware

from .config import settings
from .routers.auth import api_auth_router, oauth_router
from .routers.documents import router as documents_router
from .routers.email import router as email_router
from .routers.lawyer import router as lawyer_router
from .routers.query import router as query_router


# ---------------------------------------------------------------------------
# Application lifespan — initialise heavy resources once at startup
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- Ensure upload directory exists ---
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)

    # --- LlamaIndex global settings ---
    # We must tell LlamaIndex to use Gemini globally, otherwise it defaults to OpenAI and crashes.
    LISettings.embed_model = GoogleGenAIEmbedding(
        model_name="models/gemini-embedding-001",
        api_key=settings.gemini_api_key,
    )

    # --- Qdrant: connect and ensure collection exists ---
    qdrant_client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
    )
    if not qdrant_client.collection_exists(settings.qdrant_collection):
        qdrant_client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(size=3072, distance=Distance.COSINE),
        )
        qdrant_client.create_payload_index(
            collection_name=settings.qdrant_collection,
            field_name="user_id",
            field_schema=PayloadSchemaType.KEYWORD,
        )
        qdrant_client.create_payload_index(
            collection_name=settings.qdrant_collection,
            field_name="doc_id",
            field_schema=PayloadSchemaType.KEYWORD,
        )

    app.state.qdrant = qdrant_client

    yield

    qdrant_client.close()


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

app = FastAPI(
    title="QueryDesk — Legal Document Intelligence",
    description="Multi-user legal RAG with Google OAuth, Qdrant, and LlamaIndex.",
    version="2.0.0",
    lifespan=lifespan,
)

# Session middleware MUST be added before routers so the session is available
# in every request handler. Uses itsdangerous (HMAC-SHA256) under the hood.
app.add_middleware(
    SessionMiddleware,
    secret_key=settings.session_secret_key,
    max_age=settings.session_max_age,
    same_site="lax",
    https_only=False,  # Set to True in production (requires HTTPS)
)

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------

app.include_router(oauth_router)                           # /auth/google/*
app.include_router(api_auth_router)                        # /api/auth/me
app.include_router(documents_router, prefix="/api")        # /api/documents
app.include_router(query_router, prefix="/api")            # /api/query
app.include_router(lawyer_router, prefix="/api")           # /api/recommend-lawyer
app.include_router(email_router, prefix="/api")            # /api/email-document

# Explicit route for the dashboard SPA — must come BEFORE the StaticFiles mount.
# StaticFiles(html=True) only auto-resolves /index.html; it returns 404 for /app
# unless there is a physical folder named 'app'. FileResponse bypasses that.
@app.get("/app")
async def serve_dashboard():
    return FileResponse("frontend/app.html")

# Static files last — catches everything else (CSS, JS, assets, index.html)
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
