
from langchain_chroma import Chroma
from documind_backend.vector_store.get_embeddings import create_embeddings

# 1. Create Vector Store
def create_vector_store(embeddings):

    vector_store = Chroma(
        collection_name="Documind_data",
        embedding_function=embeddings,
        persist_directory="./chroma_db"
    )

    return vector_store


# 2. Add Documents to Vector Store
def add_in_vector_store(all_docs):

    embeddings = create_embeddings()

    vector_store = create_vector_store(
        embeddings=embeddings
    )

    vector_store.add_documents(all_docs)

    return vector_store


# 3. Perform Similarity Search
def return_vector_store_results(query, k=3):

    embeddings = create_embeddings()

    vector_store = create_vector_store(
        embeddings=embeddings
    )

    results = vector_store.similarity_search(
        query,
        k=k
    )

    return results
