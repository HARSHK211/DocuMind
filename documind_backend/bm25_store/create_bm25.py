
import hashlib
import streamlit as st
from langchain_community.retrievers import BM25Retriever


@st.cache_resource(show_spinner=False)
def _get_bm25_retriever(_all_chunks, chunks_signature):

    retriever = BM25Retriever.from_documents(_all_chunks)

    # Retrieve the top 10 matching chunks.
    retriever.k = 10

    return retriever


def bm25_keyword_search(all_chunks, query):

    if not all_chunks:
        return []

    # Create a signature so the index is rebuilt only
    # when the document chunks change.
    hasher = hashlib.sha256()

    for chunk in all_chunks:
        hasher.update(chunk.page_content.encode("utf-8"))

    chunks_signature = hasher.hexdigest()

    bm25 = _get_bm25_retriever(
        all_chunks,
        chunks_signature
    )

    return bm25.invoke(query)
