import uuid
from pathlib import Path
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from qdrant_client import QdrantClient
from qdrant_client.http import models
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from ..config import settings

UPLOAD_DIR = Path(settings.upload_dir)
UPLOAD_DIR.mkdir(exist_ok=True)

# Initialize clients globally so they aren't created on every upload
qdrant_client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)


async def ingest_document(file_bytes: bytes, filename: str, user_id: str) -> dict:
    embed_model = GoogleGenAIEmbedding(
    model_name="models/gemini-embedding-001",
    api_key=settings.gemini_api_key,
    )
    doc_id = str(uuid.uuid4())
    doc_dir = UPLOAD_DIR / user_id / doc_id
    doc_dir.mkdir(parents=True, exist_ok=True)
    (doc_dir / filename).write_bytes(file_bytes)

    reader = SimpleDirectoryReader(str(doc_dir))
    documents = reader.load_data()

    for doc in documents:
        doc.metadata["doc_id"] = doc_id
        doc.metadata["file_name"] = filename
        doc.metadata["user_id"] = user_id

    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=64)
    nodes = splitter.get_nodes_from_documents(documents)

    # Directly upload to Qdrant (bypassing LlamaIndex's async wrappers)
    points = []
    for i, node in enumerate(nodes):
        # Generate embedding for each chunk
        vector = embed_model.get_text_embedding(node.get_text())
        
        points.append(
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "text": node.get_text(),
                    "doc_id": doc_id,
                    "file_name": filename,
                    "user_id": user_id,
                    "page_label": node.metadata.get("page_label", "1")
                }
            )
        )

    qdrant_client.upsert(
        collection_name=settings.qdrant_collection,
        points=points
    )

    return {"doc_id": doc_id, "filename": filename, "num_chunks": len(nodes)}
