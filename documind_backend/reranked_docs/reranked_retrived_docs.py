
from sentence_transformers.cross_encoder import CrossEncoder


def create_ranked_docs(retrived_docs, query):
    """
    Rerank retrieved documents based on their relevance to the user's query.

    Args:
        retrived_docs (list): List of LangChain Document objects retrieved
                              through BM25 and vector search.
        query (str): User's search question.

    Returns:
        list: Top 5 documents sorted by relevance score.
              Each result contains rank, score, source, and content.

    Raises:
        ValueError: If the query or retrieved documents are invalid.
        RuntimeError: If reranking fails.
    """

    try:
        # Validate the query and retrieved documents.
        if not query or not isinstance(query, str):
            raise ValueError("Please provide a valid search query.")

        if not retrived_docs:
            return []

        # Initialize the CrossEncoder model for document reranking.
        reranker = CrossEncoder(
            "cross-encoder/ms-marco-TinyBERT-L-2-v2"
        )

        # Create query-document pairs for relevance evaluation.
        pairs = [
            (query, doc.page_content)
            for doc in retrived_docs
        ]

        # Calculate relevance scores for each query-document pair.
        scores = reranker.predict(pairs)

        # Sort documents according to their relevance scores.
        # Higher scores indicate greater relevance.
        ranked_docs = sorted(
            zip(scores, retrived_docs),
            key=lambda x: x[0],
            reverse=True
        )

        # Select the top 5 most relevant documents.
        top_docs = ranked_docs[:5]

        # Prepare the final ranked results.
        results = []

        for i, (score, doc) in enumerate(top_docs, start=1):

            # Store ranking information and document details.
            results.append({
                "rank": i,
                "score": float(score),
                "source": doc.metadata.get("source", "unknown"),
                "content": doc.page_content
            })

        # Return the top 5 ranked documents.
        return results

    except ValueError:
        raise

    except Exception as e:
        raise RuntimeError(
            f"Failed to rerank retrieved documents: {str(e)}"
        ) from e
