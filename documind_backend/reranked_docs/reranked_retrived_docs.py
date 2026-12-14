
from sentence_transformers.cross_encoder import CrossEncoder

def create_ranked_docs(retrived_docs, query):

    reranker = CrossEncoder(
        "cross-encoder/ms-marco-TinyBERT-L-2-v2"
    )

    # Create query-document pairs
    pairs = [
        (query, doc.page_content)
        for doc in retrived_docs
    ]

    # Calculate relevance scores
    scores = reranker.predict(pairs)

    # Sort documents by score
    ranked_docs = sorted(
        zip(scores, retrived_docs),
        key=lambda x: x[0],
        reverse=True
    )

    # Select top 5 documents
    top_docs = ranked_docs[:5]

    results = []

    for i, (score, doc) in enumerate(top_docs, start=1):

        results.append({
            "rank": i,
            "score": float(score),
            "source": doc.metadata.get("source", "unknown"),
            "content": doc.page_content
        })

    return results
