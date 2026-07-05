"""Command-line entry point."""

from __future__ import annotations

import argparse
import sys

from rag_pipeline.pipeline import RagPipeline

SMOKE_TEST_QUERIES = [
    "How do I fix authentication failures after a password reset?",
    "What causes database connection timeouts?",
    "Why are emails not being delivered?",
    "How do I make the perfect pizza?",
]


def run_smoke_test(pipeline: RagPipeline) -> None:
    for query in SMOKE_TEST_QUERIES:
        docs = pipeline.retriever.invoke(query)
        answer = pipeline.qa_chain.invoke(query)
        print(f"\nQ: {query}")
        print(f"Sources: {', '.join(d.metadata['ticket_id'] for d in docs)}")
        print(f"A: {answer}")


def run_single_query(pipeline: RagPipeline, query: str) -> None:
    answer, docs, _ = pipeline.conversation.ask(query)
    print(answer)
    if docs:
        print(f"\nSources: {', '.join(d.metadata['ticket_id'] for d in docs)}")


def run_interactive(pipeline: RagPipeline) -> None:
    print("SupportDesk RAG assistant. Type 'quit' to exit.\n")
    history = []
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if query.lower() in {"quit", "exit", "q"}:
            break
        if not query:
            continue

        answer, docs, history = pipeline.conversation.ask(query, history)
        print(f"Assistant: {answer}")
        if docs:
            print(f"Sources: {', '.join(d.metadata['ticket_id'] for d in docs)}")
        print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SupportDesk RAG pipeline")
    parser.add_argument("--query", help="Answer a single question and exit")
    parser.add_argument(
        "--test", action="store_true", help="Run built-in smoke-test queries and exit"
    )
    args = parser.parse_args(argv)

    try:
        pipeline = RagPipeline()
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.test:
        run_smoke_test(pipeline)
    elif args.query:
        run_single_query(pipeline, args.query)
    else:
        run_interactive(pipeline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
