import asyncio
import uuid
from pathlib import Path

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter

from ..config import settings

UPLOAD_DIR = Path(settings.upload_dir)


def _ingest_sync(
    doc_dir: Path,
    filename: str,
    doc_id: str,
    user_id: str,
    index: VectorStoreIndex,
) -> int:
    """
    Blocking work (file I/O + embedding calls) — always called via
    asyncio.to_thread so it never blocks the event loop.
    """
    reader = SimpleDirectoryReader(str(doc_dir))
    documents = reader.load_data()

    for doc in documents:
        doc.metadata["doc_id"] = doc_id
        doc.metadata["file_name"] = filename
        doc.metadata["user_id"] = user_id      # Qdrant payload filter key

    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=64)
    nodes = splitter.get_nodes_from_documents(documents)

    index.insert_nodes(nodes)
    return len(nodes)


async def ingest_document(
    file_bytes: bytes,
    filename: str,
    index: VectorStoreIndex,
    user_id: str,
) -> dict:
    """
    Full ingestion pipeline:
      save to disk → parse → chunk → embed → upsert into Qdrant

    Files are stored under uploads/<user_id>/<doc_id>/<filename> so that
    each user's uploads are isolated on disk as well as in Qdrant.
    """
    doc_id = str(uuid.uuid4())

    # Isolate on disk per user to avoid cross-user file collisions
    doc_dir = UPLOAD_DIR / user_id / doc_id
    doc_dir.mkdir(parents=True, exist_ok=True)
    (doc_dir / filename).write_bytes(file_bytes)

    num_chunks = await asyncio.to_thread(
        _ingest_sync, doc_dir, filename, doc_id, user_id, index
    )

    return {"doc_id": doc_id, "filename": filename, "num_chunks": num_chunks}
