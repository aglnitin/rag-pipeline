"""Wires ingestion, retrieval, and chain assembly into one reusable object."""

from __future__ import annotations

from rag_pipeline.chain import ConversationalRagChain, build_qa_chain
from rag_pipeline.config import Settings, get_settings
from rag_pipeline.ingest import build_corpus
from rag_pipeline.llm import get_llm
from rag_pipeline.retrieval import build_retriever


class RagPipeline:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.chunks, self.vector_store = build_corpus(self.settings)
        self.retriever = build_retriever(self.chunks, self.vector_store, self.settings)
        self.llm = get_llm(self.settings)
        self.qa_chain = build_qa_chain(self.retriever, self.llm)
        self.conversation = ConversationalRagChain(
            self.vector_store, self.retriever, self.llm, self.settings
        )
