"""LLM initialization."""

from __future__ import annotations

import os

from langchain_openai import ChatOpenAI

from rag_pipeline.config import Settings


def get_llm(settings: Settings) -> ChatOpenAI:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to a .env file or export it before running."
        )
    return ChatOpenAI(
        model=settings.chat_model,
        temperature=settings.temperature,
        timeout=settings.request_timeout,
        max_retries=settings.max_retries,
    )
