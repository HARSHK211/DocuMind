
import hashlib
import streamlit as st
from langchain_community.retrievers import BM25Retriever


@st.cache_resource(show_spinner=False)
def _get_bm25_retriever(_all_chunks, chunks_signature):
    """
    Create and cache a BM25 retriever.

    Args:
        _all_chunks: List of document chunks used to build the BM25 index.
        chunks_signature: Unique hash representing the document chunks.

    Returns:
        BM25Retriever: Cached BM25 retriever configured to return top 10 results.

    Note:
        Streamlit reuses the cached retriever when the chunks_signature
        remains unchanged.
    """

    try:
        # Build the BM25 search index using the document chunks.
        retriever = BM25Retriever.from_documents(_all_chunks)

        # Set the maximum number of matching chunks to retrieve.
        retriever.k = 10

        return retriever

    except Exception as e:
        raise RuntimeError(
            f"Failed to create BM25 retriever: {str(e)}"
        ) from e


def bm25_keyword_search(all_chunks, query):
    """
    Search document chunks using BM25 keyword-based retrieval.

    Args:
        all_chunks: List of document chunks available for searching.
        query: User's search question or keywords.

    Returns:
        list: Top 10 document chunks relevant to the query.
              Returns an empty list if no chunks are available.

    Raises:
        RuntimeError: If BM25 indexing or keyword retrieval fails.
    """

    try:
        # Check whether document chunks are available.
        if not all_chunks:
            return []

        # Generate a unique signature for the document chunks.
        # This helps identify whether the BM25 index needs rebuilding.
        hasher = hashlib.sha256()

        for chunk in all_chunks:
            hasher.update(chunk.page_content.encode("utf-8"))

        chunks_signature = hasher.hexdigest()

        # Get the cached BM25 retriever or create a new one.
        bm25 = _get_bm25_retriever(
            all_chunks,
            chunks_signature
        )

        # Perform keyword-based retrieval using the user's query.
        results = bm25.invoke(query)

        return results

    except Exception as e:
        raise RuntimeError(
            f"BM25 keyword search failed: {str(e)}"
        ) from e
