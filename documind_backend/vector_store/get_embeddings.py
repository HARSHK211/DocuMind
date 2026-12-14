
import streamlit as st

from langchain_huggingface import HuggingFaceEmbeddings


@st.cache_resource(show_spinner=False)
def create_embeddings():
    """
    Initialize and cache the HuggingFace embedding model.

    Returns:
        HuggingFaceEmbeddings: Embedding model used to convert
        document text and user queries into numerical vectors.

    Raises:
        RuntimeError: If the embedding model fails to initialize.
    """

    try:
        # Initialize the Sentence Transformer embedding model.
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",

            # Run the embedding model on CPU.
            model_kwargs={
                "device": "cpu"
            },

            # Process text in batches of 8 to manage memory usage.
            encode_kwargs={
                "batch_size": 8
            }
        )

        # Return the initialized embedding model.
        return embeddings

    except Exception as e:
        raise RuntimeError(
            f"Failed to initialize HuggingFace embeddings: {str(e)}"
        ) from e
