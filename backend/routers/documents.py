import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Request, UploadFile, status

from ..config import settings
from ..dependencies import get_current_user
from ..models.schemas import DocumentInfo, DocumentStatusResponse, DocumentUploadResponse
from ..services.ingestion import UPLOAD_DIR, ingest_document

from qdrant_client.models import FieldCondition, Filter, MatchValue

router = APIRouter(tags=["documents"])

ALLOWED_EXTENSIONS = {".pdf", ".docx"}


@router.post(
    "/documents",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    user: dict = Depends(get_current_user),
):
    """
    Validate and save a PDF or DOCX file immediately, then queue Qdrant ingestion
    as a background task and return 202 Accepted with status="processing".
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

    doc_id = str(uuid.uuid4())
    doc_dir = UPLOAD_DIR / user["sub"] / doc_id
    doc_dir.mkdir(parents=True, exist_ok=True)
    (doc_dir / file.filename).write_bytes(content)

    background_tasks.add_task(
        ingest_document,
        file_bytes=content,
        filename=file.filename,
        user_id=user["sub"],
        doc_id=doc_id,
    )
    return DocumentUploadResponse(
        doc_id=doc_id,
        filename=file.filename,
        num_chunks=0,
        status="processing",
        message="Document accepted for background processing.",
    )


@router.get("/documents/{doc_id}/status", response_model=DocumentStatusResponse)
async def get_document_status(
    doc_id: str,
    request: Request,
    user: dict = Depends(get_current_user),
):
    """
    Check whether a document has finished indexing in Qdrant.
    Returns status="ready" if at least one chunk exists, else status="processing".
    """
    client = request.app.state.qdrant
    results, _ = client.scroll(
        collection_name=settings.qdrant_collection,
        scroll_filter=Filter(
            must=[
                FieldCondition(key="user_id", match=MatchValue(value=user["sub"])),
                FieldCondition(key="doc_id", match=MatchValue(value=doc_id)),
            ]
        ),
        limit=1,
        with_payload=False,
    )
    doc_status = "ready" if results else "processing"
    return DocumentStatusResponse(doc_id=doc_id, status=doc_status)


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
