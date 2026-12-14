
from langchain_chroma import Chroma
from documind_backend.vector_store.get_embeddings import create_embeddings
import streamlit as st


@st.cache_resource
def get_embeddings():
    """Load the embedding model only once."""
    return create_embeddings()


@st.cache_resource
def create_vector_store():
    """Create or load one persistent Chroma vector store."""
    embeddings = get_embeddings()

    return Chroma(
        collection_name="Documind_data",
        embedding_function=embeddings,
        persist_directory="./chroma_db"
    )


def add_in_vector_store(all_docs, batch_size=16):
    """Add documents in small batches to reduce memory spikes."""

    vector_store = create_vector_store()

    for start in range(0, len(all_docs), batch_size):
        batch = all_docs[start:start + batch_size]
        vector_store.add_documents(batch)

    return vector_store


def return_vector_store_results(query, k=3):
    vector_store = create_vector_store()

    results = vector_store.similarity_search(
        query,
        k=k
    )

    return results
