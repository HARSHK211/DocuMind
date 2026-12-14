
from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_chunks_from_data(documents):
    """
    Split extracted documents into smaller chunks for efficient
    retrieval and question answering in the RAG pipeline.

    Args:
        documents (list): List of LangChain Document objects
                          extracted from PDF files or website URLs.

    Returns:
        list: List of smaller LangChain Document chunks with
              chunk_id and start_index stored in metadata.

    Raises:
        ValueError: If no valid documents are provided.
        RuntimeError: If document splitting fails.
    """

    try:
        # Check whether documents are available for splitting.
        if not documents:
            return []

        # Initialize the recursive text splitter.
        # It attempts to split text at natural boundaries such as
        # paragraphs, sentences, and words.
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100,
            length_function=len,
            add_start_index=True
        )

        # Split the documents into smaller text chunks.
        chunks = splitter.split_documents(documents)

        # Assign a unique chunk ID to each generated chunk.
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i

        # Return the processed document chunks.
        return chunks

    except Exception as e:
        raise RuntimeError(
            f"Failed to split documents into chunks: {str(e)}"
        ) from e
