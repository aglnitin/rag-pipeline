"""Ticket loading, chunking, and vector store construction."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_pipeline.config import Settings


def load_tickets(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def tickets_to_documents(tickets: list[dict]) -> list[Document]:
    documents = []
    for ticket in tickets:
        content = (
            f"Ticket ID: {ticket['ticket_id']}\n"
            f"Title: {ticket['title']}\n"
            f"Category: {ticket['category']}\n"
            f"Priority: {ticket['priority']}\n"
            f"Date: {ticket['created_date']} to {ticket['resolved_date']}\n\n"
            f"Problem Description:\n{ticket['description']}\n\n"
            f"Resolution:\n{ticket['resolution']}"
        )
        documents.append(
            Document(
                page_content=content,
                metadata={
                    "ticket_id": ticket["ticket_id"],
                    "title": ticket["title"],
                    "category": ticket["category"],
                    "priority": ticket["priority"],
                    "source": f"Ticket {ticket['ticket_id']}",
                },
            )
        )
    return documents


def chunk_documents(documents: list[Document], settings: Settings) -> list[Document]:
    # chunk_size is set well above typical ticket length so most tickets stay
    # in a single chunk; the splitter only kicks in for unusually long ones.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def _get_embeddings(settings: Settings) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=settings.embedding_model)


def load_or_build_vector_store(
    chunks: list[Document], settings: Settings, rebuild: bool = False
) -> Chroma:
    embeddings = _get_embeddings(settings)
    persist_dir = settings.persist_directory
    persist_dir.mkdir(parents=True, exist_ok=True)

    store = Chroma(
        collection_name=settings.collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )

    if rebuild or store._collection.count() == 0:
        existing_ids = store.get()["ids"]
        if existing_ids:
            store.delete(ids=existing_ids)
        ids = [f"{doc.metadata['ticket_id']}-{i}" for i, doc in enumerate(chunks)]
        store.add_documents(chunks, ids=ids)

    return store


def build_corpus(settings: Settings) -> tuple[list[Document], Chroma]:
    tickets = load_tickets(settings.tickets_path)
    documents = tickets_to_documents(tickets)
    chunks = chunk_documents(documents, settings)
    vector_store = load_or_build_vector_store(chunks, settings)
    return chunks, vector_store
