"""LCEL chain assembly: retrieval confidence gating and multi-turn answering."""

from __future__ import annotations

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnablePassthrough

from rag_pipeline.config import Settings
from rag_pipeline.prompts import (
    CONDENSE_QUESTION_PROMPT,
    CONVERSATIONAL_PROMPT,
    FALLBACK_MESSAGE,
    QA_PROMPT,
)


def format_docs(docs: list[Document]) -> str:
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def build_qa_chain(retriever: Runnable, llm: BaseChatModel) -> Runnable:
    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | QA_PROMPT
        | llm
        | StrOutputParser()
    )


class ConversationalRagChain:
    """Multi-turn RAG with query condensation and a relevance-score fallback gate."""

    def __init__(
        self,
        vector_store: Chroma,
        retriever: Runnable,
        llm: BaseChatModel,
        settings: Settings,
    ):
        self._vector_store = vector_store
        self._retriever = retriever
        self._settings = settings
        self._condense_chain = CONDENSE_QUESTION_PROMPT | llm | StrOutputParser()
        self._answer_chain = CONVERSATIONAL_PROMPT | llm | StrOutputParser()

    def _condense(self, question: str, history: list[BaseMessage]) -> str:
        if not history:
            return question
        return self._condense_chain.invoke({"question": question, "chat_history": history})

    def _best_relevance_score(self, query: str) -> float:
        results = self._vector_store.similarity_search_with_relevance_scores(
            query, k=self._settings.retriever_k
        )
        return results[0][1] if results else 0.0

    def ask(
        self, question: str, history: list[BaseMessage] | None = None
    ) -> tuple[str, list[Document], list[BaseMessage]]:
        history = history if history is not None else []
        standalone_query = self._condense(question, history)

        best_score = self._best_relevance_score(standalone_query)
        if best_score < self._settings.min_relevance_score:
            answer, docs = FALLBACK_MESSAGE, []
        else:
            docs = self._retriever.invoke(standalone_query)
            answer = self._answer_chain.invoke(
                {
                    "context": format_docs(docs),
                    "chat_history": history,
                    "question": question,
                }
            )

        history.append(HumanMessage(content=question))
        history.append(AIMessage(content=answer))
        return answer, docs, history
