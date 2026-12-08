import traceback
import uuid
from pathlib import Path
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from qdrant_client import QdrantClient
from qdrant_client.http import models
from llama_index.embeddings.jinaai import JinaEmbedding
from ..config import settings

UPLOAD_DIR = Path(settings.upload_dir)
UPLOAD_DIR.mkdir(exist_ok=True)

# Initialize clients globally so they aren't created on every upload
qdrant_client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)


async def ingest_document(
    file_bytes: bytes,
    filename: str,
    user_id: str,
    doc_id: str | None = None,
) -> dict:
    doc_id = doc_id or str(uuid.uuid4())
    try:
        embed_model = JinaEmbedding(
            api_key=settings.jina_api_key,
            model="jina-embeddings-v2-base-en",
        )
        doc_dir = UPLOAD_DIR / user_id / doc_id
        doc_dir.mkdir(parents=True, exist_ok=True)
        file_path = doc_dir / filename
        if not file_path.exists():
            file_path.write_bytes(file_bytes)

        reader = SimpleDirectoryReader(str(doc_dir))
        documents = reader.load_data()

        for doc in documents:
            doc.metadata["doc_id"] = doc_id
            doc.metadata["file_name"] = filename
            doc.metadata["user_id"] = user_id

        splitter = SentenceSplitter(chunk_size=512, chunk_overlap=64)
        nodes = splitter.get_nodes_from_documents(documents)

        # 1. Filter out empty chunks and extract text
        non_empty_nodes = [node for node in nodes if node.get_text().strip()]
        texts = [node.get_text() for node in non_empty_nodes]

        if texts:
            # 2. Embed all chunks in ONE batch call
            vectors = embed_model.get_text_embedding_batch(texts)

            # 3. Create all points
            points = [
                models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload={
                        "text": text,
                        "doc_id": doc_id,
                        "file_name": filename,
                        "user_id": user_id,
                        "page_label": node.metadata.get("page_label", "1"),
                    },
                )
                for node, text, vector in zip(non_empty_nodes, texts, vectors)
            ]

            # 4. Upload all points to Qdrant in ONE call
            qdrant_client.upsert(
                collection_name=settings.qdrant_collection,
                points=points,
            )

        return {"doc_id": doc_id, "filename": filename, "num_chunks": len(texts)}
    except Exception as exc:
        print(f"[ingestion] Failed to ingest '{filename}' (doc_id={doc_id}): {exc}")
        traceback.print_exc()
        return {"doc_id": doc_id, "filename": filename, "num_chunks": 0, "error": str(exc)}
