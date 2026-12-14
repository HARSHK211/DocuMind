from documind_backend.data_loaders.pdf_data_extract import load_pdf_data
from documind_backend.data_loaders.url_data_extract import load_url_data
from documind_backend.text_splitters.document_splitter import create_chunks_from_data
from documind_backend.create_llm_agent.llm_call import llm_processing
from dotenv import load_dotenv
load_dotenv()


def load_pdf(file_path):

    documents = load_pdf_data(file_path)

    return list(documents)


def load_url(url):

    documents = load_url_data(url)

    return documents

def get_chunks(documents):
    chunks=create_chunks_from_data(documents)
    return chunks


def generate_llm_response(query,retrived_docs):
    answer=llm_processing(query,retrived_docs)
    return answer






