def preprocess_combined_resullts(combined_results):
    retrived_docs = []
    seen=set()
    for doc in combined_results:
        doc_id=(
            doc.metadata.get("source","")+doc.page_content
        )
        if doc_id not in seen:
            seen.add(doc_id)
            retrived_docs.append(doc)
    return retrived_docs
