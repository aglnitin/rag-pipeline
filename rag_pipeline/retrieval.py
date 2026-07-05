"""Retriever construction.

Index strategy: hybrid (dense vector + sparse keyword) retrieval, combined
via reciprocal rank fusion. Ticket text is short, flat, and self-contained,
so a hierarchical index (tree/summary) buys nothing here. A pure vector
index misses exact-term lookups users actually type (ticket IDs, error
strings); pure keyword misses paraphrased/conceptual questions. Hybrid
covers both without added infrastructure.
"""

from __future__ import annotations

from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.runnables import Runnable, RunnableLambda

from rag_pipeline.config import Settings


def build_retriever(
    chunks: list[Document], vector_store: Chroma, settings: Settings
) -> Runnable[str, list[Document]]:
    vector_retriever = vector_store.as_retriever(
        search_type="similarity", search_kwargs={"k": settings.retriever_k}
    )
    keyword_retriever = BM25Retriever.from_documents(chunks)
    keyword_retriever.k = settings.retriever_k

    ensemble = EnsembleRetriever(
        retrievers=[vector_retriever, keyword_retriever],
        weights=[settings.vector_weight, settings.keyword_weight],
    )
    # RRF fusion returns the union of both retrievers' hits; cap to top-k of
    # the fused ranking so prompt context stays bounded.
    return ensemble | RunnableLambda(lambda docs: docs[: settings.retriever_k])
