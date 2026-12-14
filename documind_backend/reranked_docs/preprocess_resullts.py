
def preprocess_combined_resullts(combined_results):
    """
    Remove duplicate documents from combined retrieval results.

    Args:
        combined_results (list): List of LangChain Document objects
                                 obtained from different retrievers
                                 such as BM25 and vector search.

    Returns:
        list: List of unique LangChain Document objects.

    Raises:
        RuntimeError: If document preprocessing fails.
    """

    try:
        # Store the unique documents.
        retrived_docs = []

        # Maintain a set of document identifiers to detect duplicates.
        seen = set()

        # Iterate through all documents retrieved by different retrievers.
        for doc in combined_results:

            # Create a unique identifier using the source and page content.
            doc_id = (
                doc.metadata.get("source", "")
                + doc.page_content
            )

            # Check whether the document has already been processed.
            if doc_id not in seen:

                # Mark the document as processed.
                seen.add(doc_id)

                # Add the unique document to the result list.
                retrived_docs.append(doc)

        # Return the list containing only unique documents.
        return retrived_docs

    except Exception as e:
        raise RuntimeError(
            f"Failed to preprocess combined retrieval results: {str(e)}"
        ) from e
