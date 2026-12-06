from qdrant_client import QdrantClient
from qdrant_client.http import models
from groq import Groq
from ..models.schemas import Citation, QueryResponse
from ..config import settings
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

SYSTEM_PROMPT = """You are a precise legal assistant.
Answer ONLY based on the provided context clauses.
If the answer is not in the context, say "Not found in the provided documents."
Always be concise and reference specific clauses when possible."""

async def answer_question(
    question: str,
    index, # We don't use the LlamaIndex index anymore, we query Qdrant directly
    user_id: str,
    doc_id: str | None,
    top_k: int,
) -> QueryResponse:
    
    # 1. Setup Clients
    qdrant_client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    groq_client = Groq(api_key=settings.groq_api_key)
    embed_model = GoogleGenAIEmbedding(
    model_name="models/gemini-embedding-001",
    api_key=settings.gemini_api_key,
)

    # 2. Embed the user's question
    query_vector = embed_model.get_query_embedding(question)

    # 3. Build Qdrant filters
    must_conditions = [
        models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id))
    ]
    if doc_id:
        must_conditions.append(
            models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
        )

    # 4. Query Qdrant directly
    search_result = qdrant_client.query_points(
        collection_name=settings.qdrant_collection,
        query=query_vector,
        query_filter=models.Filter(must=must_conditions),
        limit=top_k,
    ).points

    # 5. Build context from results
    context_text = ""
    citations = []
    
    for i, point in enumerate(search_result):
        payload = point.payload
        text = payload.get("text", "")
        context_text += f"\n---\n{text}\n"
        
        citations.append(Citation(
            source_index=i + 1,
            file_name=payload.get("file_name", "unknown"),
            page_label=payload.get("page_label"),
            relevance_score=round(point.score, 4),
            snippet=text[:300],
        ))

    if not context_text:
        return QueryResponse(
            answer="Not found in the provided documents.",
            citations=[],
            doc_id=doc_id,
        )

    # 6. Generate answer with Groq
    prompt = f"Context:\n{context_text}\n\nQuestion: {question}\n\nAnswer:"
    
    chat_completion = groq_client.chat.completions.create(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        model=settings.llm_model,
        temperature=0.1,
    )
    
    answer = chat_completion.choices[0].message.content

    return QueryResponse(
        answer=answer,
        citations=citations,
        doc_id=doc_id,
    )
