from llama_index.core import VectorStoreIndex
from llama_index.core.vector_stores.types import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from llama_index.llms.openai import OpenAI as LlamaOpenAI

from ..config import settings
from ..models.schemas import Citation, QueryResponse

# ---------------------------------------------------------------------------
# System prompt — injected per query via a dedicated LLM instance so it
# doesn't pollute the global Settings.llm used elsewhere.
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a precise legal assistant. "
    "Answer ONLY based on the provided context clauses. "
    "If the answer is not found in the context, state clearly: "
    "'Not found in the provided documents.' "
    "Be concise and reference specific clauses or sections when possible."
)


async def answer_question(
    question: str,
    index: VectorStoreIndex,
    user_id: str,
    doc_id: str | None,
    top_k: int,
) -> QueryResponse:
    """
    Retrieve relevant chunks (always scoped to user_id) and synthesize an
    answer with inline citations.

    If doc_id is provided, an additional AND filter restricts retrieval to
    that specific document only.
    """
    filter_list: list[MetadataFilter] = [
        MetadataFilter(
            key="user_id", value=user_id, operator=FilterOperator.EQ
        )
    ]
    if doc_id:
        filter_list.append(
            MetadataFilter(
                key="doc_id", value=doc_id, operator=FilterOperator.EQ
            )
        )

    filters = MetadataFilters(
        filters=filter_list,
        condition=FilterCondition.AND,
    )

    # Create a per-query LLM instance with the legal system prompt
    llm = LlamaOpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key,
        system_prompt=SYSTEM_PROMPT,
    )

    query_engine = index.as_query_engine(
        similarity_top_k=top_k,
        filters=filters,
        response_mode="compact",
        llm=llm,
    )

    response = await query_engine.aquery(question)

    citations: list[Citation] = []
    for i, node in enumerate(response.source_nodes):
        meta = node.node.metadata
        citations.append(
            Citation(
                source_index=i + 1,
                file_name=meta.get("file_name", "unknown"),
                page_label=meta.get("page_label"),
                relevance_score=round(node.score or 0.0, 4),
                snippet=node.node.get_text()[:300],
            )
        )

    return QueryResponse(
        answer=str(response),
        citations=citations,
        doc_id=doc_id,
    )
