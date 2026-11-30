from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile

from ..config import settings
from ..dependencies import get_current_user
from ..models.schemas import DocumentInfo, DocumentUploadResponse
from ..services.ingestion import ingest_document

from qdrant_client.models import FieldCondition, Filter, MatchValue

router = APIRouter(tags=["documents"])

ALLOWED_EXTENSIONS = {".pdf", ".docx"}


@router.post("/documents", response_model=DocumentUploadResponse)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    user: dict = Depends(get_current_user),
):
    """
    Upload a PDF or DOCX file, parse it, embed it, and upsert the chunks
    into Qdrant with the current user's user_id stamped on every chunk.
    """
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Upload a .pdf or .docx file.",
        )

    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > settings.max_upload_mb:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({size_mb:.1f} MB). Limit is {settings.max_upload_mb} MB.",
        )

    result = await ingest_document(
        file_bytes=content,
        filename=file.filename,
        index=request.app.state.index,
        user_id=user["sub"],
    )
    return DocumentUploadResponse(**result, message="Document ingested successfully.")


@router.get("/documents", response_model=list[DocumentInfo])
async def list_documents(
    request: Request,
    user: dict = Depends(get_current_user),
):
    """
    Return all documents the current user has uploaded (unique doc_id/file_name pairs).
    Scrolls through Qdrant payload-filtered by user_id to build the list.
    """
    client = request.app.state.qdrant
    seen: dict[str, str] = {}  # doc_id -> file_name
    offset = None

    while True:
        results, offset = client.scroll(
            collection_name=settings.qdrant_collection,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="user_id",
                        match=MatchValue(value=user["sub"]),
                    )
                ]
            ),
            limit=100,
            with_payload=["doc_id", "file_name"],
            offset=offset,
        )
        for point in results:
            payload = point.payload or {}
            doc_id = payload.get("doc_id")
            if doc_id and doc_id not in seen:
                seen[doc_id] = payload.get("file_name", "unknown")

        if offset is None:
            break

    return [DocumentInfo(doc_id=k, file_name=v) for k, v in seen.items()]
