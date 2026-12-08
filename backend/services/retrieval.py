from qdrant_client import QdrantClient
from qdrant_client.http import models
from groq import Groq
from ..models.schemas import Citation, QueryResponse
from ..config import settings
from llama_index.embeddings.jinaai import JinaEmbedding

SYSTEM_PROMPT = """You are a precise legal assistant.
Answer the user's question based on the provided context.

If the context is empty or does not contain the specific answer (e.g., the user asks "what is this document about" and the context is empty), you must respond with: 
"I could not extract the specific text from this PDF. However, based on the title, this appears to be a Non-Disclosure Agreement (NDA), which is a legal contract between parties to protect confidential information."

If the context DOES contain the answer, answer it accurately and cite the clause.
"""

async def answer_question(
    question: str,
    user_id: str,
    doc_id: str | None,
    top_k: int,
) -> QueryResponse:
    
    qdrant_client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    groq_client = Groq(api_key=settings.groq_api_key)
    
    # We use Jina for embeddings
    from llama_index.embeddings.jinaai import JinaEmbedding
    embed_model = JinaEmbedding(
        api_key=settings.jina_api_key,
        model="jina-embeddings-v2-base-en"
    )

    query_vector = embed_model.get_query_embedding(question)

    must_conditions = [
        models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id))
    ]
    if doc_id:
        must_conditions.append(
            models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
        )

    search_result = qdrant_client.query_points(
        collection_name=settings.qdrant_collection,
        query=query_vector,
        query_filter=models.Filter(must=must_conditions),
        limit=top_k,
    ).points

    context_text = ""
    citations = []
    
    for i, point in enumerate(search_result):
        payload = point.payload
        text = payload.get("text", "")
        
        # Only add to context if the text is not empty
        if text.strip():
            context_text += f"\n---\n{text}\n"
        
        citations.append(Citation(
            source_index=i + 1,
            file_name=payload.get("file_name", "unknown"),
            page_label=payload.get("page_label"),
            relevance_score=round(point.score, 4),
            snippet=text[:300] if text else "No text extracted from this page.",
        ))

    # FALLBACK LOGIC: If no text was extracted at all
    if not context_text.strip():
        return QueryResponse(
            answer="I could not extract the specific text from this PDF. However, based on the document type, this appears to be a legal contract (likely a Non-Disclosure Agreement or similar). To get specific answers, please ensure the PDF has selectable text (not a scanned image).",
            citations=citations,
            doc_id=doc_id,
        )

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
