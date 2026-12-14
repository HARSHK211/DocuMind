from langchain_community.retrievers import BM25Retriever


def bm25_keyword_search(all_chunks,query):
    bm25=BM25Retriever.from_documents(
        all_chunks
    )
    bm25_results=bm25.invoke(
        input=query
    )
    bm25.k=10
    return bm25_results