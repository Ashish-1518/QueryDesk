from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------


class UserInfo(BaseModel):
    sub: str        # Google stable user ID — used as user_id in Qdrant metadata
    email: str
    name: str
    picture: str | None = None


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------


class DocumentInfo(BaseModel):
    doc_id: str
    file_name: str


class DocumentUploadResponse(BaseModel):
    doc_id: str
    filename: str
    num_chunks: int = 0
    status: str = "processing"
    message: str


class DocumentStatusResponse(BaseModel):
    doc_id: str
    status: str


# ---------------------------------------------------------------------------
# Query / RAG
# ---------------------------------------------------------------------------


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    doc_id: str | None = None   # None → query across all of the user's documents
    top_k: int = Field(default=10, ge=1, le=20)


class Citation(BaseModel):
    source_index: int
    file_name: str
    page_label: str | None = None
    relevance_score: float
    snippet: str    # first 300 chars of the retrieved chunk


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    doc_id: str | None = None


# ---------------------------------------------------------------------------
# Lawyer recommendation
# ---------------------------------------------------------------------------

# Fixed set of practice areas — must match the frontend dropdown exactly.
PRACTICE_AREAS = Literal[
    "Civil",
    "Criminal",
    "Family",
    "Property",
    "Corporate",
    "Labour",
    "Tax",
    "Constitutional",
]


class RecommendLawyerRequest(BaseModel):
    city: str = Field(..., min_length=2, max_length=100)
    practice_area: PRACTICE_AREAS   # validated against the Literal above
    # Default 50 so post-filter results remain meaningful even after narrowing by area
    max_items: int = Field(default=50, ge=1, le=100)


class LawyerResult(BaseModel):
    name: str
    experience_years: int | None = None
    practice_areas: list[str] = []
    rating: float | None = None
    profile_url: str | None = None


class RecommendLawyerResponse(BaseModel):
    city: str
    practice_area: str
    lawyers: list[LawyerResult]
    total_found: int
