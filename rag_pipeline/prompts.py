"""Grounding prompts. Anti-hallucination rules live here, not in the chain logic."""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

GROUNDING_RULES = """You are SupportDesk AI, a technical support assistant that answers \
using historical support ticket data.

Rules:
1. Answer using ONLY information from the provided context.
2. If the question is broad, give the best matching known issue(s) and state any assumptions.
3. If context is only partially relevant, still give the most likely guidance from it.
4. If the answer is not present in context, say "I don't have enough information in the \
ticket history to answer that question."
5. Never use outside knowledge or invent details.
6. Cite ticket IDs for every issue or resolution you mention."""

QA_PROMPT = ChatPromptTemplate.from_template(
    GROUNDING_RULES
    + "\n\nContext from support tickets:\n{context}\n\nQuestion: {question}\n\n"
    "Answer (with ticket citations):"
)

CONVERSATIONAL_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", GROUNDING_RULES + "\n\nContext:\n{context}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ]
)

CONDENSE_QUESTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given the chat history and a follow-up question, rephrase the follow-up "
            "as a standalone question that includes all necessary context from the "
            "history. If it is already standalone, return it unchanged.",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ]
)

FALLBACK_MESSAGE = (
    "I don't have enough relevant information in the ticket history to answer "
    "that question confidently."
)
