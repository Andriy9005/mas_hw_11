"""Deterministic evidence tools: exercise agent choice without web/network noise."""

from langchain.tools import tool


@tool
def knowledge_search(query: str, top_k: int = 5) -> str:
    """Search the local test knowledge base."""
    return (
        "Local evidence: naive RAG retrieves fixed-size chunks. Sentence-window "
        "retrieval embeds a sentence and returns its neighboring context. Parent-document "
        "retrieval indexes small child chunks and returns their larger parent documents."
    )


@tool
def search_web(query: str, max_results: int = 5) -> str:
    """Search the deterministic test web index."""
    return (
        "[{\"title\": \"RAG evaluation guide\", "
        "\"href\": \"https://example.org/rag-evaluation\", "
        "\"body\": \"Evaluate retrieval relevance, groundedness, answer relevance, latency and cost.\"}]"
    )


@tool
def read_url(url: str) -> str:
    """Read a deterministic test webpage."""
    return (
        "Source https://example.org/rag-evaluation: RAG evaluation should separately "
        "measure retrieval quality and generated-answer quality."
    )


ALL_EVIDENCE_TOOLS = [knowledge_search, search_web, read_url]
