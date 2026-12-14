
import streamlit as st

from langchain_chroma import Chroma
from documind_backend.vector_store.get_embeddings import create_embeddings


@st.cache_resource(show_spinner=False)
def get_embeddings():
    """
    Load and cache the HuggingFace embedding model.

    Returns:
        Embeddings: Initialized embedding model used to convert
                    document text and queries into numerical vectors.

    Raises:
        RuntimeError: If the embedding model fails to load.
    """

    try:
        # Load the embedding model using the existing embedding function.
        embeddings = create_embeddings()

        return embeddings

    except Exception as e:
        raise RuntimeError(
            f"Failed to load embedding model: {str(e)}"
        ) from e


@st.cache_resource(show_spinner=False)
def create_vector_store():
    """
    Create or load a persistent Chroma vector database.

    Returns:
        Chroma: Initialized Chroma vector store connected to
                the configured embedding model.

    Raises:
        RuntimeError: If the vector store fails to initialize.
    """

    try:
        # Get the cached embedding model.
        embeddings = get_embeddings()

        # Initialize Chroma with the collection name,
        # embedding model, and persistent storage directory.
        vector_store = Chroma(
            collection_name="Documind_data",
            embedding_function=embeddings,
            persist_directory="./chroma_db"
        )

        return vector_store

    except Exception as e:
        raise RuntimeError(
            f"Failed to initialize Chroma vector store: {str(e)}"
        ) from e


def add_in_vector_store(all_docs, batch_size=16):
    """
    Add document chunks to Chroma in smaller batches.

    Args:
        all_docs (list): List of LangChain Document chunks.
        batch_size (int): Number of documents added per batch.

    Returns:
        Chroma: Updated vector store containing the added documents.

    Raises:
        ValueError: If batch_size is not a positive integer.
        RuntimeError: If adding documents to Chroma fails.
    """

    try:
        # Check whether documents are available.
        if not all_docs:
            return create_vector_store()

        # Validate the batch size.
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        # Get the initialized Chroma vector store.
        vector_store = create_vector_store()

        # Process documents in smaller batches to reduce memory usage.
        for start in range(0, len(all_docs), batch_size):

            # Select the current batch of documents.
            batch = all_docs[start:start + batch_size]

            # Generate embeddings and add the batch to Chroma.
            vector_store.add_documents(batch)

        # Return the updated vector store.
        return vector_store

    except ValueError:
        raise

    except Exception as e:
        raise RuntimeError(
            f"Failed to add documents to Chroma: {str(e)}"
        ) from e


def return_vector_store_results(query, k=3):
    """
    Retrieve the most relevant document chunks using vector similarity search.

    Args:
        query (str): User's search query.
        k (int): Number of relevant document chunks to retrieve.

    Returns:
        list: List of LangChain Document objects ranked by
              vector similarity.

    Raises:
        ValueError: If the query or k value is invalid.
        RuntimeError: If vector similarity search fails.
    """

    try:
        # Validate the user's search query.
        if not query or not isinstance(query, str):
            raise ValueError("Please provide a valid search query.")

        # Validate the number of results to retrieve.
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer.")

        # Get the existing Chroma vector store.
        vector_store = create_vector_store()

        # Search for the most relevant document chunks.
        results = vector_store.similarity_search(
            query,
            k=k
        )

        # Return the retrieved document chunks.
        return results

    except ValueError:
        raise

    except Exception as e:
        raise RuntimeError(
            f"Vector similarity search failed: {str(e)}"
        ) from e
